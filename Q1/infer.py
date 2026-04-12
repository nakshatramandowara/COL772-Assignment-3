"""
Task 1: Inference for Classification-based Relation Extraction
Loads LoRA + classification head checkpoint, runs inference on test file.
"""

import json
import argparse
import os
import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
from util import QwenClassifier, load_jsonl2
model_name = "Qwen/Qwen2.5-1.5B"


def load_checkpoint(path, device):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    with open(os.path.join(path, "label2id.json")) as f:
        label2id = json.load(f)
    print("Loading base")
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    print("Loading LoRA adapter")
    lora_model = PeftModel.from_pretrained(base, os.path.join(path, "lora_adapter"))
    print("loading classification head")
    head_ckpt = torch.load(os.path.join(path, "head.pt"), map_location=device)
    head_type = head_ckpt.get("head_type", "linear")
    print(f"Loaded classification head with head type: {head_type}")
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


def format_input(sent, em1, em2):
    marked = sent.replace(em1, f"[EM1] {em1} [/EM1]", 1)
    marked = marked.replace(em2, f"[EM2] {em2} [/EM2]", 1)
    return marked + " <end_of_text>"



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", type=str, choices=["en", "hi", "kn"])
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output_q1")
    parser.add_argument("--checkpoint", type=str, default="output/baseline")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--data_dir", type=str, default="sft_dataset")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading checkpoint from {args.checkpoint}...")
    clf, tokenizer, label2id = load_checkpoint(args.checkpoint, device)
    clf.eval()
    id2label = {v: k for k, v in label2id.items()}

    # Load label map for Indic languages (english label → target language label)
    lang_map_files = {"hi": "hi_map.json", "kn": "kn_map.json"}
    if args.lang != "en" and args.lang in lang_map_files:
        map_path = os.path.join(args.data_dir, lang_map_files[args.lang])
        en_to_lang = json.load(open(map_path))
            # en_to_lang maps english_label -> indic_label
    else:
        en_to_lang = {}

    # Max lengths per language
    max_lengths = {"en": 156, "hi": 400, "kn": 512, "or": 512, "tcy": 512}
    max_length = max_lengths.get(args.lang, 512)

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    test_data = load_jsonl2(args.test_file)
    print(f"Test sentences: {len(test_data)}")

    # Build all (sentence_idx, mention_idx, input_text) tuples
    all_inputs = []
    for sent_idx, entry in enumerate(test_data):
        for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
            text = format_input(entry["sentText"], rm["em1Text"], rm["em2Text"])
            all_inputs.append((sent_idx, mention_idx, text))

    print(f"Total relation mentions: {len(all_inputs)}")

    # Batch inference
    predictions = {}
    with torch.no_grad():
        for i in range(0, len(all_inputs), args.batch_size):
            batch_items = all_inputs[i : i + args.batch_size]
            texts = [item[2] for item in batch_items]

            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            logits = clf(**encoded)
            preds = logits.argmax(dim=-1).cpu().tolist()

            for (sent_idx, mention_idx, _), pred_id in zip(batch_items, preds):
                en_label = id2label[pred_id]

                # Map to target language label if needed
                if args.lang != "en" and en_label != "NA" and en_to_lang:
                    final_label = en_to_lang.get(en_label, en_label)
                else:
                    final_label = en_label

                predictions.setdefault(sent_idx, {})[mention_idx] = final_label

            if (i // args.batch_size) % 10 == 0:
                print(f"  Processed {min(i + args.batch_size, len(all_inputs))}/{len(all_inputs)}")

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