from transformers import AutoTokenizer, AutoModel, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from sklearn.metrics import f1_score, classification_report
from util import REDataset, QwenClassifier
import torch
import argparse
import torch.nn.functional as F
import json
import os
import time
import random

from common import load_jsonl2, load_label_map, split_data
def build_epoch_schedule(en_loader, indic_loaders, group_spec):
    en_total = len(en_loader)
    schedule = []
    idx = {"en": 0}
    
    while idx["en"] < en_total:
        group = []
        for lang, count in group_spec:
            for _ in range(count):
                if lang == "en" and idx["en"] >= en_total:
                    break
                group.append(lang)
                if lang == "en":
                    idx["en"] += 1
        random.shuffle(group)
        schedule.extend(group)
        
    return schedule

if __name__ == '__main__':
    # ─── Config ───
    model_name = "Qwen/Qwen2.5-1.5B"
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_length", type=int, default=400)
    parser.add_argument("--hindi_max_length", type=int, default=400)
    parser.add_argument("--kannada_max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--label2id_path", type=str, default="label2id.json")
    parser.add_argument("--output_path", type=str, default="output_q1")
    parser.add_argument("--accumulation_steps", type=int, default=2)
    parser.add_argument("--lora_lr", type=float, default=1e-4)
    parser.add_argument("--embed_lr", type=float, default=5e-5)
    parser.add_argument("--cls_lr", type=float, default=5e-4)
    parser.add_argument("--lora_layers", type=int, default=16)
    # parser.add_argument("--lora_targets", type=str, default="qv", choices=["qv", "qkvo"])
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
    accelerator.print(f"LoRA: {args.lora_layers} layers")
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

    #Load Data
    train_data = load_jsonl2("../en_sft_dataset/train.jsonl")
    val_data = load_jsonl2("../en_sft_dataset/valid.jsonl")
    hindi_train_data = load_jsonl2("../sft_dataset/hi_train.jsonl")
    kannada_train_data = load_jsonl2("../sft_dataset/kn_train.jsonl")

    with open(args.label2id_path) as f:
        label2id = json.load(f)

    hindi_label_map = load_label_map("hi")
    kannada_label_map = load_label_map("kn")


    hindi_train_data, hindi_val_data = split_data(hindi_train_data)
    kannada_train_data, kannada_val_data = split_data(kannada_train_data)

    # English-only dataset
    en_train_dataset = REDataset(train_data, tokenizer, label2id, max_length=args.max_length, name="en_train")

    # Indic datasets
    hindi_train_dataset = REDataset(hindi_train_data, tokenizer, label2id, max_length=args.hindi_max_length, label_map=hindi_label_map, name="hi_train")
    kannada_train_dataset = REDataset(kannada_train_data, tokenizer, label2id, max_length=args.kannada_max_length, label_map=kannada_label_map, name="kn_train")

    # Val datasets
    val_dataset = REDataset(val_data, tokenizer, label2id, max_length=args.max_length, name="en_val")
    hindi_val_dataset = REDataset(hindi_val_data, tokenizer, label2id, max_length=args.hindi_max_length, label_map=hindi_label_map, name="hi_val")
    kannada_val_dataset = REDataset(kannada_val_data, tokenizer, label2id, max_length=args.kannada_max_length, label_map=kannada_label_map, name="kn_val")

    accelerator.print(f"\n─── Data ───")
    accelerator.print(f"English train: {len(en_train_dataset)}")
    accelerator.print(f"Val: {len(val_dataset)} en, {len(hindi_val_dataset)} hi, {len(kannada_val_dataset)} kn")
    accelerator.print(f"Classes: {len(label2id)}")

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    # 1. Define your desired batch ratio
    group_spec = [("en", 15), ("hi", 2), ("kn", 2)] 
 #batch size ratio is also different
    # 2. Setup individual dataloaders
    train_loaders = {
        "en": DataLoader(en_train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True),
        "hi": DataLoader(hindi_train_dataset, batch_size=args.batch_size//3, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True),
        "kn": DataLoader(kannada_train_dataset, batch_size=args.batch_size//4, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
    }
  
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    hindi_val_loader = DataLoader(hindi_val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    kannada_val_loader = DataLoader(kannada_val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)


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
    # Calculate batches per epoch based on the group spec
    indic_loaders = {k: v for k, v in train_loaders.items() if k != "en"}
    sample_schedule = build_epoch_schedule(train_loaders["en"], indic_loaders, group_spec)
    batches_per_epoch = len(sample_schedule)
    
    # Calculate total steps (ALL epochs are now mixed)
    total_steps = (args.num_epochs * batches_per_epoch) // args.accumulation_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    # Prepare the model, optimizer, scheduler, and validation loaders normally
    clf, optimizer, scheduler, val_loader, hindi_val_loader, kannada_val_loader = accelerator.prepare(
        clf, optimizer, scheduler, val_loader, hindi_val_loader, kannada_val_loader
    )
    
    # Prepare the training loaders dictionary
    train_loaders = {lang: accelerator.prepare(ldr) for lang, ldr in train_loaders.items()}

    # clf = torch.compile(clf)

   
    total_params = sum(p.numel() for p in clf.parameters())
    trainable_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
    accelerator.print(f"\n─── Model ───")
    accelerator.print(f"Total: {total_params:,} | Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


    # ─── F1 setup ───
    na_label_id = label2id.get("NA", None)
    non_na_label_ids = [v for k, v in label2id.items() if k != "NA"]
    id2label = {v: k for k, v in label2id.items()}



# ─── Train ───
def run_epoch(clf, train_loaders, schedule, optimizer, scheduler):
    clf.train()
    total_loss = 0
    correct = 0
    total = 0
    start_time = time.time()
    last_log_time = time.time()

    # Initialize iterators for all loaders
    loader_iters = {lang: iter(ldr) for lang, ldr in train_loaders.items() if ldr is not None}

    for step, lang in enumerate(schedule):
        # Safely fetch the next batch, resetting the iterator if it runs out
        try:
            batch = next(loader_iters[lang])
        except StopIteration:
            loader_iters[lang] = iter(train_loaders[lang])
            batch = next(loader_iters[lang])

        labels = batch.pop("labels")

        with accelerator.accumulate(clf):
            logits = clf(**batch)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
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
            accelerator.print(f"  Train step {step}/{len(schedule)} [{lang}] — "
                              f"loss: {loss.item():.4f} — acc: {correct/total:.4f} — "
                              f"lr: {lr:.2e} — {sps:.0f} samples/s — "
                              f"last 100: {step_time:.1f}s")

    elapsed = time.time() - start_time
    avg_loss = total_loss / len(schedule)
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


# ─── Main Loop ───
accelerator.print(f"\n─── Training [{args.run_name}] ───")
best_val_f1 = 0.0
for epoch in range(args.num_epochs):
    accelerator.print(f"\nEpoch {epoch+1}/{args.num_epochs}")
    accelerator.print("-" * 50)

    accelerator.print("  [Mixed: en + hi + kn]")
    indic_loaders = {k: v for k, v in train_loaders.items() if k != "en"}
    schedule = build_epoch_schedule(train_loaders["en"], indic_loaders, group_spec)
    
    # Pass the train_loaders dictionary and the mixed schedule
    train_loss, train_acc = run_epoch(clf, train_loaders, schedule, optimizer, scheduler)

    is_last = (epoch == args.num_epochs - 1)
    with torch.no_grad():
        val_f1 = run_eval(clf, val_loader, "En", verbose=is_last)
        val_f1_hindi = run_eval(clf, hindi_val_loader, "Hi", verbose=is_last)
        val_f1_kannada = run_eval(clf, kannada_val_loader, "Kn", verbose=is_last)
        combined_f1 = 0.85 * val_f1 + 0.075 * val_f1_hindi + 0.075 * val_f1_kannada

    if combined_f1 > best_val_f1 and accelerator.is_main_process:
        best_val_f1 = combined_f1
        save_checkpoint(clf, tokenizer, label2id, args.output_path)
    elif accelerator.is_main_process:
        accelerator.print(f"  No improvement (best micro-F1={best_val_f1:.4f})")

accelerator.print(f"\n[{args.run_name}] Done — Best val micro-F1: {best_val_f1:.4f}")