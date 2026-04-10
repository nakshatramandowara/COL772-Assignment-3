from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import json
import argparse
import unicodedata

# ─── Args ───
parser = argparse.ArgumentParser()
parser.add_argument("--lang", type=str, required=True, choices=["en", "hi", "kn", "or", "tcy"])
parser.add_argument("--test_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, default="output_q2")
parser.add_argument("--batch_size", type=int, default=32)
args = parser.parse_args()

model_name = "Qwen/Qwen2.5-1.5B"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Load model ───
tokenizer = AutoTokenizer.from_pretrained(f"{args.output_dir}/tokenizer")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
model = PeftModel.from_pretrained(base, f"{args.output_dir}/re_adapter")
model = model.to(device).eval()

# ─── Label maps ───
SHORT_TO_LABEL = json.load(open(f"{args.output_dir}/short_to_label.json"))
VALID_LABELS = list(SHORT_TO_LABEL.keys()) + ["NA"]

LANG_LABEL_MAP = {}
if args.lang != "en":
    LANG_LABEL_MAP = json.load(open(f"sft_dataset/{args.lang}_map.json"))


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


# ─── Entity markers ───
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def add_entity_markers(data_point, index):
    text = data_point["sentText"]
    e1 = data_point["relationMentions"][index]["em1Text"]
    e2 = data_point["relationMentions"][index]["em2Text"]
    if e1 not in text or e2 not in text:
        text, e1, e2 = strip_accents(text), strip_accents(e1), strip_accents(e2)
    placeholder = "§§ENT*ITY§§"
    if e1 in e2:
        text = text.replace(e2, placeholder, 1)
        text = text.replace(e1, f"[EM1]{e1}[/EM1]", 1)
        text = text.replace(placeholder, f"[EM2]{e2}[/EM2]")
    elif e2 in e1:
        text = text.replace(e1, placeholder, 1)
        text = text.replace(e2, f"[EM2]{e2}[/EM2]", 1)
        text = text.replace(placeholder, f"[EM1]{e1}[/EM1]")
    else:
        text = text.replace(e1, f"[EM1]{e1}[/EM1]", 1)
        text = text.replace(e2, f"[EM2]{e2}[/EM2]", 1)
    return text + "<end_of_text>"


def short_to_output_label(short_label):
    if short_label == "NA":
        en_label = "NA"
    else:
        en_label = SHORT_TO_LABEL.get(short_label, "NA")
    if args.lang == "en":
        return en_label
    return LANG_LABEL_MAP.get(en_label, en_label)


# ─── Load test data ───
test_data = [json.loads(l) for l in open(args.test_path, encoding="utf-8") if l.strip()]
print(f"Loaded {len(test_data)} test sentences for lang={args.lang}")

# ─── Flatten into prompts ───
prompts = []
for si, dp in enumerate(test_data):
    for ri in range(len(dp["relationMentions"])):
        marked = add_entity_markers(dp, ri)
        prompt = f"Sentence: {marked}\nRelation:"
        prompts.append((si, ri, prompt))

print(f"Total prompts: {len(prompts)}")

# ─── Batched inference with constrained decoding ───
for batch_start in range(0, len(prompts), args.batch_size):
    batch = prompts[batch_start:batch_start + args.batch_size]
    texts = [p[2] for p in batch]

    encodings = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)

    # Track per-sample prompt length for trie walk
    prompt_lengths = []
    for text in texts:
        ids = tokenizer.encode(text, return_tensors="pt")
        prompt_lengths.append(ids.shape[1])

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