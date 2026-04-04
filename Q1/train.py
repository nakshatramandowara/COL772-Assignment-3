from transformers import AutoTokenizer, AutoModel, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from torch import nn
from collections import Counter
import torch
import argparse
import torch.nn.functional as F
import json
import os
import time
import unicodedata


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# ─── Config ───
model_name = "Qwen/Qwen2.5-1.5B"

parser = argparse.ArgumentParser()
parser.add_argument("--max_length", type=int, default=256)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--num_epochs", type=int, default=5)
parser.add_argument("--train_path", type=str, default="en_sft_dataset/train.jsonl")
parser.add_argument("--val_path", type=str, default="en_sft_dataset/valid.jsonl")
parser.add_argument("--label2id_path", type=str, default="output/label2id.json")
parser.add_argument("--output_path", type=str, default="output")
parser.add_argument("--accumulation_steps", type=int, default=1)
args = parser.parse_args()

accelerator = Accelerator(mixed_precision="fp16",gradient_accumulation_steps=args.accumulation_steps)

accelerator.print(f"\n─── Config ───")
accelerator.print(f"Model: {model_name}")
accelerator.print(f"Max length: {args.max_length}")
accelerator.print(f"Batch size per GPU: {args.batch_size}")
accelerator.print(f"Num GPUs: {accelerator.num_processes}")
accelerator.print(f"Effective batch size: {args.batch_size * accelerator.num_processes}")
accelerator.print(f"Epochs: {args.num_epochs}")


# ─── Tokenizer + Model ───
accelerator.print(f"\n─── Loading model ───")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)

special_tokens = {"additional_special_tokens": ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]}
tokenizer.add_special_tokens(special_tokens)

lora_layers = 8
num_layers = 28
target_modules = []
for i in range(num_layers - lora_layers, num_layers):
    target_modules.append(f"layers.{i}.self_attn.q_proj")
    target_modules.append(f"layers.{i}.self_attn.v_proj")

lora_config = LoraConfig(
    r=16, lora_alpha=32, target_modules=target_modules,
    lora_dropout=0.05, bias="none", task_type="FEATURE_EXTRACTION",
)
model = get_peft_model(model, lora_config)
if accelerator.is_main_process:
    model.print_trainable_parameters()

new_token_ids = tokenizer.convert_tokens_to_ids(
    ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]
)


# ─── Data ───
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


class REDataset(Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length):
        em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
        end_id = tokenizer.convert_tokens_to_ids("<end_of_text>")
        items = [(ex, j) for ex in examples for j in range(len(ex["relationMentions"]))]

        marked_texts = [add_entity_markers(ex, j) for ex, j in items]
        labels = [label2id[ex["relationMentions"][j]["label"]] for ex, j in items]
        encodings = tokenizer(marked_texts, truncation=True, max_length=max_length, padding=False)

        self.data = []
        skipped = 0
        for i in range(len(marked_texts)):
            ids = encodings["input_ids"][i]
            try:
                em2_pos = ids.index(em2_close_id)
                end_pos = ids.index(end_id)
            except ValueError:
                skipped += 1
                continue
            self.data.append({
                "input_ids": ids,
                "attention_mask": encodings["attention_mask"][i],
                "em2_close_position": em2_pos,
                "end_position": end_pos,
                "labels": labels[i],
            })
        print(f"Skipped {skipped} examples due to truncation")
       

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ─── Model ───
class QwenClassifier(nn.Module):
    def __init__(self, base_model, d_model, num_classes, new_token_ids, tokenizer):
        super().__init__()
        self.base_model = base_model
        self.new_token_ids = new_token_ids
        self.og_vocab_size = base_model.config.vocab_size

        base_embeds = base_model.get_input_embeddings().weight.data
        self.new_embeds = nn.Embedding(len(new_token_ids), d_model)
        with torch.no_grad():
            self.new_embeds.weight[0] = base_embeds[tokenizer.encode("[", add_special_tokens=False)[0]]
            self.new_embeds.weight[1] = base_embeds[tokenizer.encode("]", add_special_tokens=False)[0]]
            self.new_embeds.weight[2] = base_embeds[tokenizer.encode("(", add_special_tokens=False)[0]]
            self.new_embeds.weight[3] = base_embeds[tokenizer.encode(")", add_special_tokens=False)[0]]
            self.new_embeds.weight[4] = base_embeds[tokenizer.eos_token_id]

        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, input_ids, attention_mask, em2_close_position, end_position, **kwargs):
        is_new = input_ids >= self.og_vocab_size
        safe_ids = torch.where(is_new, torch.zeros_like(input_ids), input_ids)
        embeds = self.base_model.get_input_embeddings()(safe_ids).detach()

        local_idx = torch.clamp(input_ids - self.og_vocab_size, min=0)
        new_emb = self.new_embeds(local_idx)
        embeds = torch.where(is_new.unsqueeze(-1), new_emb.to(embeds.dtype), embeds)

        hidden = self.base_model(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state

        b = torch.arange(hidden.size(0), device=hidden.device)
        pooled = torch.cat([hidden[b, em2_close_position], hidden[b, end_position]], dim=-1)
        return self.classifier(pooled.float())


# ─── Load Data ───
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

train_data = load_jsonl(args.train_path)
val_data = load_jsonl(args.val_path)

with open(args.label2id_path) as f:
    label2id = json.load(f)

train_dataset = REDataset(train_data, tokenizer, label2id, max_length=args.max_length)
val_dataset = REDataset(val_data, tokenizer, label2id, max_length=args.max_length)

accelerator.print(f"\n─── Data ───")
accelerator.print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Classes: {len(label2id)}")

collator = DataCollatorWithPadding(tokenizer=tokenizer)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)


# ─── Init ───
clf = QwenClassifier(
    base_model=model, d_model=model.config.hidden_size,
    num_classes=len(label2id), new_token_ids=new_token_ids, tokenizer=tokenizer,
)
clf =torch.compile(clf)
optimizer = AdamW([
    {"params": clf.base_model.parameters(), "lr": 2e-4},
    {"params": clf.new_embeds.parameters(), "lr": 1e-4},
    {"params": clf.classifier.parameters(), "lr": 1e-3},
], weight_decay=0.01, eps=1e-6)

scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs * len(train_loader))

clf, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
    clf, optimizer, train_loader, val_loader, scheduler
)

total_params = sum(p.numel() for p in clf.parameters())
trainable_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
accelerator.print(f"\n─── Model ───")
accelerator.print(f"Total: {total_params:,} | Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


# ─── Train/Eval ───
def run_epoch(clf, loader, optimizer=None, scheduler=None):
    is_training = optimizer is not None
    phase = "Train" if is_training else "Val"
    clf.train() if is_training else clf.eval()

    total_loss = 0
    correct = 0
    total = 0
    start_time = time.time()
    last_log_time = time.time()

    for step, batch in enumerate(loader):
        labels = batch.pop("labels")

        # --- PROFILER BLOCK ---
        if step == 5 and is_training:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                with accelerator.accumulate(clf):
                    logits = clf(**batch)
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(clf.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            
            # Only print on the main GPU to avoid double-printing
            if accelerator.is_main_process:
                accelerator.print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
            continue


        # Standard Training Step
        with accelerator.accumulate(clf):
            logits = clf(**batch)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.05)

            if is_training:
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

        if step % 100 == 0:
            now = time.time()
            step_time = 0 if step == 0 else now - last_log_time
            last_log_time = now
            lr = optimizer.param_groups[0]["lr"] if optimizer else 0
            elapsed = now - start_time
            sps = total / elapsed if elapsed > 0 else 0
            accelerator.print(f"  {phase} step {step}/{len(loader)} — "
                              f"loss: {loss.item():.4f} — acc: {correct/total:.4f} — "
                              f"lr: {lr:.2e} — {sps:.0f} samples/s — "
                              f"last 100: {step_time:.1f}s")

    elapsed = time.time() - start_time
    avg_loss = total_loss / len(loader)
    acc = correct / total
    accelerator.print(f"  {phase} done in {elapsed:.1f}s — avg loss: {avg_loss:.4f} — acc: {acc:.4f}")
    return avg_loss, acc



# ─── Save/Load ───
def save_checkpoint(clf, tokenizer, label2id, path):
    # Bypass Accelerate's buggy unwrap_model completely.
    # We will manually peel off the wrappers.
    model_to_save = clf
    
    # 1. Peel off the DistributedDataParallel (DDP) wrapper
    if hasattr(model_to_save, "module"):
        model_to_save = model_to_save.module
        
    # 2. Peel off the torch.compile() wrapper
    if hasattr(model_to_save, "_orig_mod"):
        model_to_save = model_to_save._orig_mod
        
    os.makedirs(path, exist_ok=True)
    
    # Save components
    model_to_save.base_model.save_pretrained(os.path.join(path, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
    torch.save({
        "new_embeds": model_to_save.new_embeds.state_dict(),
        "classifier": model_to_save.classifier.state_dict(),
        "new_token_ids": model_to_save.new_token_ids,
    }, os.path.join(path, "head.pt"))
    json.dump(label2id, open(os.path.join(path, "label2id.json"), "w"))
    
    # Only print from the main process
    if hasattr(accelerator, "is_main_process") and accelerator.is_main_process:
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
    clf = QwenClassifier(
        lora_model, base.config.hidden_size,
        num_classes=len(label2id), new_token_ids=head_ckpt["new_token_ids"], tokenizer=tok,
    ).to(device)
    clf.new_embeds.load_state_dict(head_ckpt["new_embeds"])
    clf.classifier.load_state_dict(head_ckpt["classifier"])
    return clf, tok, label2id


# ─── Main Loop ───
accelerator.print(f"\n─── Training ───")
best_val_acc = 0.0
for epoch in range(args.num_epochs):
    accelerator.print(f"\nEpoch {epoch+1}/{args.num_epochs}")
    accelerator.print("-" * 50)

    train_loss, train_acc = run_epoch(clf, train_loader, optimizer, scheduler)
    with torch.no_grad():
        val_loss, val_acc = run_epoch(clf, val_loader)

    accelerator.print(f"\nEpoch {epoch+1} — Train: {train_loss:.4f}/{train_acc:.4f} — Val: {val_loss:.4f}/{val_acc:.4f}")

    if val_acc > best_val_acc and accelerator.is_main_process:
        best_val_acc = val_acc
        save_checkpoint(clf, tokenizer, label2id, args.output_path)
    elif accelerator.is_main_process:
        accelerator.print(f"  No improvement (best={best_val_acc:.4f})")

accelerator.print(f"\nDone — Best val acc: {best_val_acc:.4f}")