import os

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import json
import argparse
from train import SHORT_TO_LABEL,system_prompt
from common import load_jsonl2, add_entity_markers, load_label_map


# Args 
parser = argparse.ArgumentParser()
parser.add_argument("--lang", type=str, required=True, choices=["en", "hi", "kn", "or", "tcy"])
parser.add_argument("--test_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, default="output")
parser.add_argument("--batch_size", type=int, default=32)
# parser.add_argument("--map_path", type=str, default=None)
args = parser.parse_args()
LANG_LABEL_MAP=load_label_map(args.lang, invert=False)
model_name = "Qwen/Qwen2.5-1.5B"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
tokenizer = AutoTokenizer.from_pretrained(f"{args.output_dir}/tokenizer")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"


base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
# Apply CLM adapter and merge

model = PeftModel.from_pretrained(base, f"{args.output_dir}/clm_adapter")
model = model.merge_and_unload()
# Load RE adapter on top
model = PeftModel.from_pretrained(model, f"{args.output_dir}/re_adapter")
model = model.to(device).eval()

VALID_LABELS = list(SHORT_TO_LABEL.keys()) 

# ─── Constrained decoding trie ───
class LabelTrie:
    def __init__(self, labels, tokenizer):
        self.root = {}
        self.eos = tokenizer.eos_token_id
        for label in labels:
            ids = tokenizer.encode(f" {label}", add_special_tokens=False)
            node = self.root
            for tid in ids:
                node = node.setdefault(tid, {})
            node[self.eos] = {}  # mark end

    def allowed_tokens(self, generated_ids):
        node = self.root
        for tid in generated_ids:
            tid = tid.item() if hasattr(tid, "item") else tid
            if tid in node:
                node = node[tid]
            else:
                return [self.eos]
        allowed = [k for k in node.keys()]
        return allowed if allowed else [self.eos]

trie = LabelTrie(VALID_LABELS, tokenizer)


def short_to_output_label(short_label):
    en_label = SHORT_TO_LABEL.get(short_label, "NA")
    if args.lang == "en":
        return en_label
    return LANG_LABEL_MAP.get(en_label, en_label)


# ─── Load test data ───
# test_data = [json.loads(l) for l in open(args.test_path, encoding="utf-8") if l.strip()]
test_data = load_jsonl2(args.test_path)
print(f"Loaded {len(test_data)} test sentences for lang={args.lang}")


#create prompts
prompts = []
for si, dp in enumerate(test_data):
    for ri in range(len(dp["relationMentions"])):
        em1=ri["em1Text"]
        em2=ri["em2Text"]
        marked = add_entity_markers(dp, ri, e1_markers=["@","@"], e2_markers=["#", "#"])
        chat_prompt = (f"{system_prompt}\nSentence: {marked}\nSubject: {em1} -> Object: {em2}\nRelation:")
        prompts.append((si, ri, chat_prompt))

print(f"Total prompts: {len(prompts)}")



# Batched inference with constrained decoding ───
for batch_start in range(0, len(prompts), args.batch_size):
    batch = prompts[batch_start:batch_start + args.batch_size]
    texts = [p[2] for p in batch]

    encodings = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False,
                          max_length=1024).to(device)

    # # Track per-sample prompt length for walk
    # prompt_lengths = []
    # for text in texts:
    #     ids = tokenizer.encode(text, return_tensors="pt")
    #     prompt_lengths.append(ids.shape[1])

    # With left-padding, all prompts end at the same position.
    # But input_ids include padding, so prompt_length in the padded tensor
    # is the same for all: encodings["input_ids"].shape[1]
    padded_prompt_len = encodings["input_ids"].shape[1]

    def prefix_allowed(batch_id, input_ids):
        gen_ids = input_ids[padded_prompt_len:]
        return trie.allowed_tokens(gen_ids)

    with torch.no_grad():
        output_ids = model.generate(
            **encodings,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            prefix_allowed_tokens_fn=prefix_allowed,
        )

    for i, (si, ri, _) in enumerate(batch):
        generated = tokenizer.decode(output_ids[i][padded_prompt_len:], skip_special_tokens=True).strip()
        label = short_to_output_label(generated)
        test_data[si]["relationMentions"][ri]["label"] = label

    if batch_start % (args.batch_size * 10) == 0:
        print(f"  {batch_start}/{len(prompts)} done")

# ─── Write output ───
out_path = f"{args.output_dir}/output_{args.lang}.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for dp in test_data:
        f.write(json.dumps(dp, ensure_ascii=False) + "\n")

print(f"Saved {len(test_data)} predictions to {out_path}")