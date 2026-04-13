"""
Task 1: Inference for Classification-based Relation Extraction
"""

import json
import argparse
import os
import torch
from common import add_entity_markers, load_jsonl2,load_label_map
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
from util import QwenClassifier


MAX_LENGTHS = {"en": 156, "hi": 400, "kn": 512, "or": 512, "tcy": 512}
def load_checkpoint(path, device, model_name="Qwen/Qwen2.5-1.5B"):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"),local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    with open(os.path.join(path, "label2id.json")) as f:
        label2id = json.load(f)
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16,local_files_only=False).to(device)
    lora_model = PeftModel.from_pretrained(base, os.path.join(path, "lora_adapter"),local_files_only=True).to(device)
    head_ckpt = torch.load(os.path.join(path, "head.pt"), map_location=device)
    head_type = head_ckpt.get("head_type", "linear")
    clf = QwenClassifier(
        lora_model, base.config.hidden_size,
        num_classes=len(label2id),
        new_token_ids=head_ckpt["new_token_ids"],
        tokenizer=tok,
        head_type=head_type,
    ).to(device)
    clf.new_embeds.load_state_dict(head_ckpt["new_embeds"])
    clf.classifier.load_state_dict(head_ckpt["classifier"])
    return clf, tok, label2id

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", type=str, choices=["en", "hi", "kn", "or", "tcy"])
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output/baseline/")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    if(args.checkpoint is None):
        args.checkpoint=args.output_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading checkpoint from {args.checkpoint}...")
    clf, tokenizer, label2id = load_checkpoint(args.checkpoint, device)
    clf.eval()
    id2label = {v: k for k, v in label2id.items()}
    print(f"Model loaded. Classes: {len(label2id)}")
    # Label map: english → target language
    en_to_lang = load_label_map(args.lang, invert=False) #will return {} for english, and en to lang map for other languages

    # Special token ids for position extraction
    em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_text>")
    max_length = MAX_LENGTHS.get(args.lang, 512)

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    test_data = load_jsonl2(args.test_file)
    print(f"Test sentences: {len(test_data)}")

    # Build (sent_idx, mention_idx, marked_text) tuples
    all_inputs = []
    for sent_idx, entry in enumerate(test_data):
        for mention_idx in range(len(entry.get("relationMentions", []))):
            text = add_entity_markers(entry, mention_idx,e1_markers=["[EM1]", "[/EM1]"], e2_markers=["[EM2]", "[/EM2]"], suffix="<end_of_text>")
            all_inputs.append((sent_idx, mention_idx, text))
    print(f"Total relation mentions: {len(all_inputs)}")

    # Batch inference
    predictions = {}
    with torch.no_grad():
        for i in range(0, len(all_inputs), args.batch_size):
            batch_items = all_inputs[i : i + args.batch_size]
            texts = [item[2] for item in batch_items]

            encoded = tokenizer(
                texts, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)

            ids = encoded["input_ids"]
            em2_close_position = (ids == em2_close_id).long().argmax(dim=-1)
            end_position = (ids == eot_id).long().argmax(dim=-1)

            logits = clf(
                input_ids=ids,
                attention_mask=encoded["attention_mask"],
                em2_close_position=em2_close_position,
                end_position=end_position,
            )
            preds = logits.argmax(dim=-1).cpu().tolist()

            for (sent_idx, mention_idx, _), pred_id in zip(batch_items, preds):
                en_label = id2label[pred_id]
                if en_label != "NA" and en_to_lang:
                    final_label = en_to_lang.get(en_label, en_label)
                else:
                    final_label = en_label
                predictions.setdefault(sent_idx, {})[mention_idx] = final_label

            if (i // args.batch_size) % 10 == 0:
                done = min(i + args.batch_size, len(all_inputs))
                print(f"  {done}/{len(all_inputs)}")

    # Write output
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"output_{args.lang}.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for sent_idx, entry in enumerate(test_data):
            out_entry = {
                "articleId": entry.get("articleId", ""),
                "sentId": entry.get("sentId", ""),
                "sentText": entry["sentText"],
                "relationMentions": [],
            }
            for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
                label = predictions.get(sent_idx, {}).get(mention_idx, "NA")
                out_entry["relationMentions"].append({
                    "em1Text": rm["em1Text"],
                    "em2Text": rm["em2Text"],
                    "label": label,
                })
            f.write(json.dumps(out_entry, ensure_ascii=False) + "\n")

    print(f"Output written to {output_path}")