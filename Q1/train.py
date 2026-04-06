from transformers import AutoTokenizer, AutoModel, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from sklearn.metrics import f1_score, classification_report
from util import REDataset, QwenClassifier
from collections import Counter
import torch
import argparse
import torch.nn.functional as F
import json
import os
import time
import random



# ─── Config ───
model_name = "Qwen/Qwen2.5-1.5B"

parser = argparse.ArgumentParser()
parser.add_argument("--max_length", type=int, default=156)
parser.add_argument("--hindi_max_length", type=int, default=400)
parser.add_argument("--kannada_max_length", type=int, default=512)
parser.add_argument("--batch_size", type=int, default=15)
parser.add_argument("--num_epochs", type=int, default=5)
parser.add_argument("--train_path", type=str, default="en_sft_dataset/train.jsonl")
parser.add_argument("--val_path", type=str, default="en_sft_dataset/valid.jsonl")
parser.add_argument("--label2id_path", type=str, default="output/label2id.json")
parser.add_argument("--output_path", type=str, default="output")
parser.add_argument("--accumulation_steps", type=int, default=4)
parser.add_argument("--lora_lr", type=float, default=1e-4)
parser.add_argument("--embed_lr", type=float, default=5e-5)
parser.add_argument("--cls_lr", type=float, default=5e-4)
parser.add_argument("--lora_layers", type=int, default=14)
parser.add_argument("--lora_targets", type=str, default="qv", choices=["qv", "qkvo"])
parser.add_argument("--head_type", type=str, default="linear", choices=["linear", "mlp"])
parser.add_argument("--run_name", type=str, default="final")
args = parser.parse_args()

accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=args.accumulation_steps)

accelerator.print(f"\n─── Config [{args.run_name}] ───")
accelerator.print(f"Model: {model_name}")
accelerator.print(f"Max length: en={args.max_length}, hi={args.hindi_max_length}, kn={args.kannada_max_length}")
accelerator.print(f"Batch size per GPU: {args.batch_size}, accum: {args.accumulation_steps}")
accelerator.print(f"Effective batch size: {args.batch_size * accelerator.num_processes * args.accumulation_steps}")
accelerator.print(f"Epochs: {args.num_epochs}")
accelerator.print(f"LR: lora={args.lora_lr}, embed={args.embed_lr}, cls={args.cls_lr}")
accelerator.print(f"LoRA: {args.lora_layers} layers, targets={args.lora_targets}")
accelerator.print(f"Head: {args.head_type}")


# ─── Tokenizer + Model ───
accelerator.print(f"\n─── Loading model ───")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)

special_tokens = {"additional_special_tokens": ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]}
tokenizer.add_special_tokens(special_tokens)

num_layers = 28
target_modules = []
for i in range(num_layers - args.lora_layers, num_layers):
    target_modules.append(f"layers.{i}.self_attn.q_proj")
    target_modules.append(f"layers.{i}.self_attn.v_proj")
    if args.lora_targets == "qkvo":
        target_modules.append(f"layers.{i}.self_attn.k_proj")
        target_modules.append(f"layers.{i}.self_attn.o_proj")

lora_config = LoraConfig(
    r=16, lora_alpha=32, target_modules=target_modules,
    lora_dropout=0.1, bias="none", task_type="FEATURE_EXTRACTION",
)
model = get_peft_model(model, lora_config)
if accelerator.is_main_process:
    model.print_trainable_parameters()

new_token_ids = tokenizer.convert_tokens_to_ids(
    ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]
)


# ─── Load Data ───
def load_jsonl2(path):
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError:
        pass
    results = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if results:
        return results
    decoder = json.JSONDecoder()
    idx = 0
    results = []
    while idx < len(content):
        if content[idx] in ' \t\n\r':
            idx += 1
            continue
        try:
            obj, end_idx = decoder.raw_decode(content, idx)
            results.append(obj)
            idx = end_idx
        except json.JSONDecodeError:
            idx += 1
    return results


def split_data(data, val_ratio=0.2, seed=42):
    random.seed(seed)
    data = data.copy()
    random.shuffle(data)
    split = int(len(data) * (1 - val_ratio))
    return data[:split], data[split:]


train_data = [json.loads(line) for line in open(args.train_path, encoding="utf-8") if line.strip()]
val_data = [json.loads(line) for line in open(args.val_path, encoding="utf-8") if line.strip()]
hindi_train_data = load_jsonl2("sft_dataset/hi_train.jsonl")
kannada_train_data = load_jsonl2("sft_dataset/kn_train.jsonl")

with open(args.label2id_path) as f:
    label2id = json.load(f)

hindi_label_map = json.load(open("sft_dataset/hi_map.json"))
hindi_label_map = {v: k for k, v in hindi_label_map.items()}
kannada_label_map = json.load(open("sft_dataset/kn_map.json"))
kannada_label_map = {v: k for k, v in kannada_label_map.items()}
kannada_label_map["/ಸ್ಥಳ/ದೇಶ/ರಾಜಧಾನ"] = "/location/country/capital"

hindi_train_data, hindi_val_data = split_data(hindi_train_data)
kannada_train_data, kannada_val_data = split_data(kannada_train_data)

# English-only dataset
en_train_dataset = REDataset(train_data, tokenizer, label2id, max_length=args.max_length, name="en_train")

# Indic datasets
hindi_train_dataset = REDataset(hindi_train_data, tokenizer, label2id, max_length=args.hindi_max_length, label_map=hindi_label_map, name="hi_train")
kannada_train_dataset = REDataset(kannada_train_data, tokenizer, label2id, max_length=args.kannada_max_length, label_map=kannada_label_map, name="kn_train")

# Mixed dataset (English + upsampled Indic)
mixed_train_dataset = REDataset(train_data, tokenizer, label2id, max_length=args.max_length, name="en_train_mixed")
mixed_train_dataset.data.extend(25 * hindi_train_dataset.data)
mixed_train_dataset.data.extend(25 * kannada_train_dataset.data)

# Val datasets
val_dataset = REDataset(val_data, tokenizer, label2id, max_length=args.max_length, name="en_val")
hindi_val_dataset = REDataset(hindi_val_data, tokenizer, label2id, max_length=args.hindi_max_length, label_map=hindi_label_map, name="hi_val")
kannada_val_dataset = REDataset(kannada_val_data, tokenizer, label2id, max_length=args.kannada_max_length, label_map=kannada_label_map, name="kn_val")

accelerator.print(f"\n─── Data ───")
accelerator.print(f"English train: {len(en_train_dataset)}")
accelerator.print(f"Mixed train: {len(mixed_train_dataset)} (en + 30x hi + 30x kn)")
accelerator.print(f"Val: {len(val_dataset)} en, {len(hindi_val_dataset)} hi, {len(kannada_val_dataset)} kn")
accelerator.print(f"Classes: {len(label2id)}")
accelerator.print(f"Strategy: epoch 1 = English only (fast), epoch 2+ = mixed")

collator = DataCollatorWithPadding(tokenizer=tokenizer)
en_train_loader = DataLoader(en_train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
mixed_train_loader = DataLoader(mixed_train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
hindi_val_loader = DataLoader(hindi_val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
kannada_val_loader = DataLoader(kannada_val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)


# # ─── Compute class weights ───
# label_counts = Counter(d["labels"] for d in en_train_dataset.data)
# num_classes = len(label2id)
# total_samples = sum(label_counts.values())
# class_weights = torch.tensor(
#     [total_samples / (num_classes * label_counts.get(i, 1)) for i in range(num_classes)],
#     dtype=torch.float32
# )
# class_weights = torch.log1p(class_weights)#use log dampening to prevent extreme weights
# class_weights = class_weights / class_weights.mean()
# accelerator.print(f"\n─── Class weights (log-dampened) ───")
# accelerator.print(f"Min: {class_weights.min():.2f}, Max: {class_weights.max():.2f}, Mean: {class_weights.mean():.2f}")


# ─── Init ───
clf = QwenClassifier(
    base_model=model, d_model=model.config.hidden_size,
    num_classes=len(label2id), new_token_ids=new_token_ids, tokenizer=tokenizer,
    head_type=args.head_type,
)

optimizer = AdamW([
    {"params": clf.base_model.parameters(), "lr": args.lora_lr},
    {"params": clf.new_embeds.parameters(), "lr": args.embed_lr},
    {"params": clf.classifier.parameters(), "lr": args.cls_lr},
], weight_decay=0.01, eps=1e-6)

total_steps = (len(en_train_loader) + (args.num_epochs - 1) * len(mixed_train_loader)) // args.accumulation_steps
scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

clf, optimizer, en_train_loader, mixed_train_loader, val_loader, hindi_val_loader, kannada_val_loader, scheduler = accelerator.prepare(
    clf, optimizer, en_train_loader, mixed_train_loader, val_loader, hindi_val_loader, kannada_val_loader, scheduler
)
clf = torch.compile(clf)

# Move class weights to device after accelerator.prepare
# class_weights = class_weights.to(accelerator.device)

total_params = sum(p.numel() for p in clf.parameters())
trainable_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
accelerator.print(f"\n─── Model ───")
accelerator.print(f"Total: {total_params:,} | Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


# ─── F1 setup ───
na_label_id = label2id.get("NA", None)
non_na_label_ids = [v for k, v in label2id.items() if k != "NA"]
id2label = {v: k for k, v in label2id.items()}


# ─── Train ───
def run_epoch(clf, loader, optimizer, scheduler):
    clf.train()
    total_loss = 0
    correct = 0
    total = 0
    start_time = time.time()
    last_log_time = time.time()

    for step, batch in enumerate(loader):
        labels = batch.pop("labels")

        with accelerator.accumulate(clf):
            logits = clf(**batch)
            loss = F.cross_entropy(logits, labels,label_smoothing=0.1)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(clf.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        preds = accelerator.gather_for_metrics(logits.argmax(dim=-1))
        labs = accelerator.gather_for_metrics(labels)
        correct += (preds == labs).sum().item()
        total += labs.size(0)

        if step % 200 == 0:
            now = time.time()
            step_time = 0 if step == 0 else now - last_log_time
            last_log_time = now
            lr = optimizer.param_groups[0]["lr"]
            elapsed = now - start_time
            sps = total / elapsed if elapsed > 0 else 0
            accelerator.print(f"  Train step {step}/{len(loader)} — "
                              f"loss: {loss.item():.4f} — acc: {correct/total:.4f} — "
                              f"lr: {lr:.2e} — {sps:.0f} samples/s — "
                              f"last 100: {step_time:.1f}s")

    elapsed = time.time() - start_time
    avg_loss = total_loss / len(loader)
    acc = correct / total
    accelerator.print(f"  Train done in {elapsed:.1f}s — avg loss: {avg_loss:.4f} — acc: {acc:.4f}")
    return avg_loss, acc


# ─── Eval ───
def run_eval(clf, loader, name="Val", verbose=False):
    clf.eval()
    all_preds = []
    all_labels = []
    total_loss = 0

    for batch in loader:
        labels = batch.pop("labels")
        logits = clf(**batch)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        preds = accelerator.gather_for_metrics(logits.argmax(dim=-1))
        labs = accelerator.gather_for_metrics(labels)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labs.cpu().tolist())

    micro = f1_score(all_labels, all_preds, average="micro")
    macro = f1_score(all_labels, all_preds, average="macro", labels=non_na_label_ids, zero_division=0)
    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    avg_loss = total_loss / len(loader)
    accelerator.print(f"  {name}: loss={avg_loss:.4f} acc={acc:.4f} micro-F1={micro:.4f} macro-F1={macro:.4f}")

    if verbose:
        report = classification_report(
            all_labels, all_preds,
            labels=list(range(len(id2label))),
            target_names=[id2label[i] for i in range(len(id2label))],
            zero_division=0
        )
        accelerator.print(report)

    return micro


# ─── Save/Load ───
def save_checkpoint(clf, tokenizer, label2id, path):
    model_to_save = clf
    if hasattr(model_to_save, "module"):
        model_to_save = model_to_save.module
    if hasattr(model_to_save, "_orig_mod"):
        model_to_save = model_to_save._orig_mod

    os.makedirs(path, exist_ok=True)
    model_to_save.base_model.save_pretrained(os.path.join(path, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
    torch.save({
        "new_embeds": model_to_save.new_embeds.state_dict(),
        "classifier": model_to_save.classifier.state_dict(),
        "new_token_ids": model_to_save.new_token_ids,
        "head_type": args.head_type,
    }, os.path.join(path, "head.pt"))
    json.dump(label2id, open(os.path.join(path, "label2id.json"), "w"))
    accelerator.print(f"  Saved checkpoint to {path}")


def load_checkpoint(path, device):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    with open(os.path.join(path, "label2id.json")) as f:
        label2id = json.load(f)
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    lora_model = PeftModel.from_pretrained(base, os.path.join(path, "lora_adapter"))
    head_ckpt = torch.load(os.path.join(path, "head.pt"), map_location=device)
    head_type = head_ckpt.get("head_type", "linear")
    clf = QwenClassifier(
        lora_model, base.config.hidden_size,
        num_classes=len(label2id), new_token_ids=head_ckpt["new_token_ids"], tokenizer=tok,
        head_type=head_type,
    ).to(device)
    clf.new_embeds.load_state_dict(head_ckpt["new_embeds"])
    clf.classifier.load_state_dict(head_ckpt["classifier"])
    return clf, tok, label2id


# ─── Main Loop ───
accelerator.print(f"\n─── Training [{args.run_name}] ───")
best_val_f1 = 0.0
for epoch in range(args.num_epochs):
    accelerator.print(f"\nEpoch {epoch+1}/{args.num_epochs}")
    accelerator.print("-" * 50)

    if epoch == 0:
        accelerator.print("  [English only]")
        train_loss, train_acc = run_epoch(clf, en_train_loader, optimizer, scheduler)
    else:
        accelerator.print("  [Mixed: en + hi + kn]")
        train_loss, train_acc = run_epoch(clf, mixed_train_loader, optimizer, scheduler)

    is_last = (epoch == args.num_epochs - 1)
    with torch.no_grad():
        val_f1 = run_eval(clf, val_loader, "En", verbose=is_last)
        val_f1_hindi = run_eval(clf, hindi_val_loader, "Hi", verbose=is_last)
        val_f1_kannada = run_eval(clf, kannada_val_loader, "Kn", verbose=is_last)
        combined_f1 = 0.6 * val_f1 + 0.2 * val_f1_hindi + 0.2 * val_f1_kannada

    if combined_f1 > best_val_f1 and accelerator.is_main_process:
        best_val_f1 = combined_f1
        save_checkpoint(clf, tokenizer, label2id, args.output_path)
    elif accelerator.is_main_process:
        accelerator.print(f"  No improvement (best micro-F1={best_val_f1:.4f})")

accelerator.print(f"\n[{args.run_name}] Done — Best val micro-F1: {best_val_f1:.4f}")