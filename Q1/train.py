from transformers import AutoTokenizer, AutoModel, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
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
    return "".join([c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)])

# ─── Config ───
model_name = "Qwen/Qwen2.5-1.5B"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU count: {torch.cuda.device_count()}")

parser = argparse.ArgumentParser()
parser.add_argument("--max_length", type=int, default=256)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--num_epochs", type=int, default=5)
parser.add_argument("--accumulation_steps", type=int, default=1)
parser.add_argument("--train_path", type=str, default="en_sft_dataset/train.jsonl")
parser.add_argument("--val_path", type=str, default="en_sft_dataset/valid.jsonl")
parser.add_argument("--label2id_path", type=str, default="output/label2id.json")
parser.add_argument("--output_path", type=str, default="output")
args = parser.parse_args()

print(f"\n─── Config ───")
print(f"Model: {model_name}")
print(f"Max length: {args.max_length}")
print(f"Batch size: {args.batch_size}")
print(f"Epochs: {args.num_epochs}")
print(f"Accumulation steps: {args.accumulation_steps}")
print(f"Effective batch size: {args.batch_size * args.accumulation_steps}")

# ─── Tokenizer + Model ───
print(f"\n─── Loading model ───")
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
    r=16,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="FEATURE_EXTRACTION",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

new_token_ids = tokenizer.convert_tokens_to_ids(
    ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]
)
print(f"New token IDs: {dict(zip(['[EM1]', '[/EM1]', '[EM2]', '[/EM2]', '<end_of_text>'], new_token_ids))}")

# ─── Data ───
def add_entity_markers(data_point, index):
    text = data_point["sentText"]
    entity_1 = data_point["relationMentions"][index]["em1Text"]
    entity_2 = data_point["relationMentions"][index]["em2Text"]

    # Normalize only if exact match fails
    if entity_1 not in text or entity_2 not in text:
        text = strip_accents(text)
        entity_1 = strip_accents(entity_1)
        entity_2 = strip_accents(entity_2)

    placeholder = "§§ENT*ITY§§"
    if entity_1 in entity_2:
        text = text.replace(entity_2, placeholder, 1)
        text = text.replace(entity_1, f"[EM1]{entity_1}[/EM1]", 1)
        text = text.replace(placeholder, f"[EM2]{entity_2}[/EM2]")
    elif entity_2 in entity_1:
        text = text.replace(entity_1, placeholder, 1)
        text = text.replace(entity_2, f"[EM2]{entity_2}[/EM2]", 1)
        text = text.replace(placeholder, f"[EM1]{entity_1}[/EM1]")
    else:
        text = text.replace(entity_1, f"[EM1]{entity_1}[/EM1]", 1)
        text = text.replace(entity_2, f"[EM2]{entity_2}[/EM2]", 1)

    text = text + "<end_of_text>"
    return text


class REDataset(Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length):
        self.em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
        self.end_id = tokenizer.convert_tokens_to_ids("<end_of_text>")
        items = [(ex, j) for ex in examples for j in range(len(ex["relationMentions"]))]
        self.data=[]
        marked_texts=[add_entity_markers(ex, j) for ex, j in items]
        labels = [label2id[ex["relationMentions"][j]["label"]] for ex, j in items]
        encodings = tokenizer(marked_texts, truncation=True, max_length=max_length, padding=False)
    
        for i in range(len(marked_texts)):
            input_ids = encodings["input_ids"][i]
            attention_mask = encodings["attention_mask"][i]
            self.data.append({"input_ids": input_ids,"attention_mask": attention_mask,
                "em2_close_position": input_ids.index(self.em2_close_id),
                "end_position": input_ids.index(self.end_id),
                "labels": labels[i]})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ─── Model ───
class QwenClassifier(nn.Module):
    def __init__(self, base_model, d_model, num_classes, new_token_ids, tokenizer):
        super().__init__()
        self.base_model = base_model
        base_embeds = base_model.get_input_embeddings().weight.data
        self.new_token_ids = new_token_ids
        self.og_vocab_size = base_model.config.vocab_size
        self.new_embeds = nn.Embedding(len(new_token_ids), d_model)
        with torch.no_grad():
            self.new_embeds.weight[0] = base_embeds[tokenizer.encode("[", add_special_tokens=False)[0]]
            self.new_embeds.weight[1] = base_embeds[tokenizer.encode("]", add_special_tokens=False)[0]]
            self.new_embeds.weight[2] = base_embeds[tokenizer.encode("(", add_special_tokens=False)[0]]
            self.new_embeds.weight[3] = base_embeds[tokenizer.encode(")", add_special_tokens=False)[0]]
            self.new_embeds.weight[4] = base_embeds[tokenizer.eos_token_id]
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, input_ids, attention_mask, em2_close_position, end_position, **kwargs):
        is_new_token = (input_ids >= self.og_vocab_size)
        safe_input_ids = torch.where(is_new_token, torch.zeros_like(input_ids), input_ids)
        sentence_embeds = self.base_model.get_input_embeddings()(safe_input_ids).detach()

        local_indices = torch.clamp(input_ids - self.og_vocab_size, min=0)
        new_embeds = self.new_embeds(local_indices)
        sentence_embeds = torch.where(
            is_new_token.unsqueeze(-1),
            new_embeds.to(sentence_embeds.dtype),
            sentence_embeds
        )

        outputs = self.base_model(
            inputs_embeds=sentence_embeds,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state

        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        em2_vectors = hidden_states[batch_indices, em2_close_position]
        end_vectors = hidden_states[batch_indices, end_position]

        pooled_representation = torch.cat([em2_vectors, end_vectors], dim=-1)
        return self.classifier(pooled_representation.float())


# ─── Load Data ───
def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

train_data = load_jsonl(args.train_path)
val_data = load_jsonl(args.val_path)

with open(args.label2id_path, "r") as f:
    label2id = json.load(f)

train_dataset = REDataset(train_data, tokenizer, label2id, max_length=args.max_length)
val_dataset = REDataset(val_data, tokenizer, label2id, max_length=args.max_length)

print(f"\n─── Data ───")
print(f"Raw sentences — train: {len(train_data)}, val: {len(val_data)}")
print(f"Flattened examples — train: {len(train_dataset)}, val: {len(val_dataset)}")
print(f"Number of classes: {len(label2id)}")

train_label_counts = Counter([item["labels"] for item in train_dataset.data])
print(f"Train label distribution:")
for label, count in train_label_counts.most_common():
    print(f"  {label}: {count} ({100*count/len(train_dataset):.1f}%)")


collator = DataCollatorWithPadding(tokenizer=tokenizer)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

# ─── Init ───
clf = QwenClassifier(
    base_model=model,
    d_model=model.config.hidden_size,
    num_classes=len(label2id),
    new_token_ids=new_token_ids,
    tokenizer=tokenizer,
)

clf = clf.to(device)

# Wrap in DataParallel if multiple GPUs available
use_dp = torch.cuda.device_count() > 1
if use_dp:
    clf = nn.DataParallel(clf)
    print(f"Using DataParallel with {torch.cuda.device_count()} GPUs")

# Access the underlying model (unwrap DataParallel if needed)
clf_unwrapped = clf.module if use_dp else clf

total_params = sum(p.numel() for p in clf.parameters())
trainable_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
print(f"\n─── Model ───")
print(f"Total params: {total_params:,}")
print(f"Trainable params: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
print(f"Classifier head: {clf_unwrapped.classifier.in_features} -> {clf_unwrapped.classifier.out_features}")
print(f"New embeds: {clf_unwrapped.new_embeds.num_embeddings} x {clf_unwrapped.new_embeds.embedding_dim}")

if device.type == "cuda":
    print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"GPU memory reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")

optimizer = AdamW([
    {"params": clf_unwrapped.base_model.parameters(), "lr": 2e-4},
    {"params": clf_unwrapped.new_embeds.parameters(), "lr": 1e-4},
    {"params": clf_unwrapped.classifier.parameters(), "lr": 1e-3},
], weight_decay=0.01, fused=True, eps=1e-6)

scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs * len(train_loader))
scaler = GradScaler()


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
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        # Profile first batch only
        if step == 0 and is_training:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                with autocast(device_type="cuda", dtype=torch.float16):
                    logits = clf(**batch)
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                scaler.scale(loss).backward()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
            optimizer.zero_grad()
            continue

        with autocast(device_type="cuda", dtype=torch.float16):
            logits = clf(**batch)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.05)

        if is_training:
            scaled_loss = loss / args.accumulation_steps
            scaler.scale(scaled_loss).backward()

            if (step + 1) % args.accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(clf.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        total_loss += loss.item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)

        if step % 100 == 0:
            now = time.time()
            step_time = 0 if step == 0 else now - last_log_time
            last_log_time = now
            lr = optimizer.param_groups[0]["lr"] if optimizer else 0
            elapsed = now - start_time
            samples_per_sec = total / elapsed if elapsed > 0 else 0
            print(f"  {phase} step {step}/{len(loader)} — "
                  f"loss: {loss.item():.4f} — acc: {correct/total:.4f} — "
                  f"lr: {lr:.2e} — {samples_per_sec:.0f} samples/s — "
                  f"last 100 steps: {step_time:.1f}s")

    elapsed = time.time() - start_time
    avg_loss = total_loss / len(loader)
    acc = correct / total
    print(f"  {phase} done in {elapsed:.1f}s — avg loss: {avg_loss:.4f} — acc: {acc:.4f}")

    return avg_loss, acc


# ─── Save/Load ───
def save_checkpoint(clf, tokenizer, label2id, path):
    model_to_save = clf.module if isinstance(clf, nn.DataParallel) else clf
    os.makedirs(path, exist_ok=True)
    model_to_save.base_model.save_pretrained(os.path.join(path, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
    torch.save({
        "new_embeds": model_to_save.new_embeds.state_dict(),
        "classifier": model_to_save.classifier.state_dict(),
        "new_token_ids": model_to_save.new_token_ids,
    }, os.path.join(path, "head.pt"))
    json.dump(label2id, open(os.path.join(path, "label2id.json"), "w"))

    adapter_path = os.path.join(path, "lora_adapter")
    for f in os.listdir(adapter_path):
        fpath = os.path.join(adapter_path, f)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / 1e6
            print(f"  Saved {f}: {size_mb:.1f} MB")
    head_size = os.path.getsize(os.path.join(path, "head.pt")) / 1e6
    print(f"  Saved head.pt: {head_size:.1f} MB")


def load_checkpoint(path, device):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    with open(os.path.join(path, "label2id.json"), "r") as f:
        label2id = json.load(f)
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    lora_model = PeftModel.from_pretrained(base, os.path.join(path, "lora_adapter"))

    head_ckpt = torch.load(os.path.join(path, "head.pt"), map_location=device)
    clf = QwenClassifier(
        lora_model, base.config.hidden_size,
        num_classes=len(label2id),
        new_token_ids=head_ckpt["new_token_ids"],
        tokenizer=tok,
    ).to(device)
    clf.new_embeds.load_state_dict(head_ckpt["new_embeds"])
    clf.classifier.load_state_dict(head_ckpt["classifier"])
    return clf, tok, label2id


# ─── Main Loop ───
print(f"\n─── Training ───")
best_val_acc = 0.0
for epoch in range(args.num_epochs):
    print(f"\nEpoch {epoch+1}/{args.num_epochs}")
    print("-" * 50)

    train_loss, train_acc = run_epoch(clf, train_loader, optimizer, scheduler)
    with torch.no_grad():
        val_loss, val_acc = run_epoch(clf, val_loader)

    print(f"\nEpoch {epoch+1}/{args.num_epochs} Summary — "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} — "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_checkpoint(clf, tokenizer, label2id, args.output_path)
        print(f"  Saved best model (val_acc={val_acc:.4f})")
    else:
        print(f"  No improvement (best={best_val_acc:.4f})")

print(f"\n─── Done ───")
print(f"Best val accuracy: {best_val_acc:.4f}")