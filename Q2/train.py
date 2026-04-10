from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from datasets import load_dataset
import torch
import argparse
import os
import time
import json
import random
import unicodedata

model_name = "Qwen/Qwen2.5-1.5B"

# Schedule: 15 en + 2 hi + 2 kn + 1 or + 1 tcy = 21 per group
group_spec = [("en", 15), ("hi", 2), ("kn", 2), ("or", 1), ("tcy", 1)]
parser = argparse.ArgumentParser()
# CLM phase
parser.add_argument("--clm_batch_size", type=int, default=4)
parser.add_argument("--clm_epochs", type=int, default=1)
parser.add_argument("--clm_lr", type=float, default=1e-4)
parser.add_argument("--clm_max_length", type=int, default=512)
parser.add_argument("--max_articles", type=int, default=5000)
# RE phase
parser.add_argument("--en_batch_size", type=int, default=20)
parser.add_argument("--hi_batch_size", type=int, default=10)
parser.add_argument("--kn_batch_size", type=int, default=8)
parser.add_argument("--or_batch_size", type=int, default=8)
parser.add_argument("--tcy_batch_size", type=int, default=8)
parser.add_argument("--re_epochs", type=int, default=3)
parser.add_argument("--re_lr", type=float, default=1e-4)
parser.add_argument("--en_max_length", type=int, default=192)
parser.add_argument("--hi_max_length", type=int, default=448)
parser.add_argument("--kn_max_length", type=int, default=512)
parser.add_argument("--or_max_length", type=int, default=512)
parser.add_argument("--tcy_max_length", type=int, default=512)
# Shared
parser.add_argument("--lora_layers", type=int, default=16)
parser.add_argument("--clm_accumulation_steps", type=int, default=4)
parser.add_argument("--re_accumulation_steps", type=int, default=2)
parser.add_argument("--output_path", type=str, default="output_q2")
parser.add_argument("--run_name", type=str, default="task2")
args = parser.parse_args()

accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=args.clm_accumulation_steps)

LABEL_TO_SHORT = {
    "/location/location/contains":                        "A_contains_B",
    "/people/person/nationality":                         "A_citizen_of_B",
    "/location/country/capital":                          "A_capital_is_B",
    "/people/person/place_lived":                         "A_lived_in_B",
    "/location/administrative_division/country":          "A_division_of_B",
    "/location/country/administrative_divisions":         "A_has_division_B",
    "/business/person/company":                           "A_works_at_B",
    "/location/neighborhood/neighborhood_of":             "A_neighborhood_of_B",
    "/people/person/place_of_birth":                      "A_born_in_B",
    "/people/deceased_person/place_of_death":             "A_died_in_B",
    "/business/company/founders":                         "A_founded_by_B",
    "/people/person/children":                            "A_parent_of_B",
    "/business/company/place_founded":                    "A_founded_in_B",
    "/business/company_shareholder/major_shareholder_of": "A_invests_in_B",
    "/business/company/major_shareholders":               "A_investor_is_B",
    "/sports/sports_team_location/teams":                 "A_hosts_team_B",
    "/sports/sports_team/location":                       "A_plays_in_B",
    "/people/person/religion":                            "A_religion_B",
    "/people/ethnicity/geographic_distribution":          "A_ethnicity_in_B",
    "/business/company/advisors":                         "A_advisor_is_B",
    "/people/person/ethnicity":                           "A_ethnicity_B",
    "/people/ethnicity/people":                           "A_ethnicity_of_B",
    "/people/person/profession":                          "A_profession_B",
    "/business/company/industry":                         "A_industry_B",
}
SHORT_TO_LABEL = {v: k for k, v in LABEL_TO_SHORT.items()}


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


# ─── Datasets ───
class WikiChunkDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.chunks = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            for i in range(0, len(ids) - max_length, max_length):
                self.chunks.append(ids[i:i + max_length])

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}


class REGenDataset(Dataset):
    def __init__(self, raw_data, tokenizer, max_length, label_map=None, name=""):
        self.data = []
        skipped = 0
        for dp in raw_data:
            for i, rm in enumerate(dp["relationMentions"]):
                label = rm["label"]
                if label_map:
                    label = label_map.get(label, label)
                short_label = LABEL_TO_SHORT[label]

                marked = add_entity_markers(dp, i)
                prompt = f"Sentence: {marked}\nRelation:"
                target = f" {short_label}"

                prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                target_ids = tokenizer.encode(target, add_special_tokens=False)
                input_ids = prompt_ids + target_ids

                if len(input_ids) > max_length:
                    skipped += 1
                    continue

                self.data.append({
                    "input_ids": input_ids,
                    "labels": [-100] * len(prompt_ids) + target_ids,
                })

        accelerator.print(f"  {name}: {len(self.data)} examples ({skipped} skipped)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return {
            "input_ids": torch.tensor(d["input_ids"], dtype=torch.long),
            "attention_mask": torch.ones(len(d["input_ids"]), dtype=torch.long),
            "labels": torch.tensor(d["labels"], dtype=torch.long),
        }


def collate_pad(batch, pad_id=0):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, attention_mask, labels = [], [], []
    for b in batch:
        pad_len = max_len - len(b["input_ids"])
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
        attention_mask.append(torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        labels.append(torch.cat([b["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
    return {"input_ids": torch.stack(input_ids), "attention_mask": torch.stack(attention_mask), "labels": torch.stack(labels)}


# ─── Helpers ───
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    try:
        data = json.loads(content)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(l) for l in content.splitlines() if l.strip()]

def split_data(data, val_ratio=0.2, seed=42):
    random.seed(seed)
    data = data.copy()
    random.shuffle(data)
    split = int(len(data) * (1 - val_ratio))
    return data[:split], data[split:]


def build_epoch_schedule(en_loader, indic_loaders, group_spec):
    """
    group_spec: list of (lang, count) e.g. [("en",15),("hi",2),("kn",2),("or",1),("tcy",1)]
    
    Materializes all batches from each loader (triggering shuffle),
    then builds groups with the specified counts per language.
    Indic loaders cycle when exhausted. Groups are internally shuffled.
    """
    all_batches = {}
    for lang, _ in group_spec:
        if lang == "en":
            all_batches["en"] = list(en_loader)
        else:
            all_batches[lang] = list(indic_loaders[lang])

    idx = {lang: 0 for lang in all_batches}
    schedule = []
    en_total = len(all_batches["en"])

    while idx["en"] < en_total:
        group = []
        for lang, count in group_spec:
            for _ in range(count):
                if lang == "en" and idx["en"] >= en_total:
                    break
                batch_list = all_batches[lang]
                bi = idx[lang] % len(batch_list)
                group.append((lang, batch_list[bi]))
                idx[lang] += 1

        random.shuffle(group)
        schedule.extend(group)

    return schedule


# ═══════════════════════════════════════════
# PHASE 1: CLM pretraining on Oriya + Tulu
# ═══════════════════════════════════════════

accelerator.print(f"\n{'='*50}")
accelerator.print(f"PHASE 1: CLM Pretraining on Or + Tcy Wikipedia")
accelerator.print(f"{'='*50}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

texts = []
for lang in ["or", "tcy"]:
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train")
    articles = [a["text"] for a in ds.select(range(min(args.max_articles, len(ds)))) if len(a["text"]) > 100]
    accelerator.print(f"  {lang}: {len(articles)} articles")
    texts.extend(articles)

wiki_dataset = WikiChunkDataset(texts, tokenizer, args.clm_max_length)
accelerator.print(f"  Total chunks: {len(wiki_dataset)}")
wiki_loader = DataLoader(wiki_dataset, batch_size=args.clm_batch_size, shuffle=True, num_workers=2, pin_memory=True)

model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)

num_layers = 28
target_modules = []
for i in range(num_layers - args.lora_layers, num_layers):
    target_modules.append(f"model.layers.{i}.self_attn.q_proj")
    target_modules.append(f"model.layers.{i}.self_attn.v_proj")

lora_config = LoraConfig(
    r=16, lora_alpha=32, target_modules=target_modules,
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
if accelerator.is_main_process:
    model.print_trainable_parameters()

clm_optimizer = AdamW(model.parameters(), lr=args.clm_lr, weight_decay=0.01)
clm_steps = len(wiki_loader) * args.clm_epochs // args.clm_accumulation_steps
clm_scheduler = CosineAnnealingLR(clm_optimizer, T_max=clm_steps, eta_min=1e-6)

model, clm_optimizer, wiki_loader, clm_scheduler = accelerator.prepare(
    model, clm_optimizer, wiki_loader, clm_scheduler
)

for epoch in range(args.clm_epochs):
    model.train()
    total_loss = 0
    start = time.time()
    for step, batch in enumerate(wiki_loader):
        with accelerator.accumulate(model):
            out = model(**batch)
            accelerator.backward(out.loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            clm_optimizer.step()
            clm_scheduler.step()
            clm_optimizer.zero_grad()
        total_loss += out.loss.item()
        if step % 100 == 0:
            accelerator.print(f"  step {step}/{len(wiki_loader)} loss={out.loss.item():.4f} lr={clm_optimizer.param_groups[0]['lr']:.2e}")
    accelerator.print(f"  CLM epoch {epoch+1} done in {time.time()-start:.0f}s — avg loss={total_loss/len(wiki_loader):.4f}")


# ═══════════════════════════════════════════
# PHASE 2: RE generation fine-tuning
# ═══════════════════════════════════════════

accelerator.print(f"\n{'='*50}")
accelerator.print(f"PHASE 2: RE Generation Fine-tuning")
accelerator.print(f"{'='*50}")

accelerator.wait_for_everyone()
del wiki_loader, wiki_dataset, texts, clm_optimizer, clm_scheduler
torch.cuda.empty_cache()

model = accelerator.unwrap_model(model)
accelerator.gradient_accumulation_steps = args.re_accumulation_steps

# ─── Load RE data ───
accelerator.print("Loading RE data...")
en_train = [json.loads(l) for l in open("en_sft_dataset/train.jsonl", encoding="utf-8") if l.strip()]
en_val = [json.loads(l) for l in open("en_sft_dataset/valid.jsonl", encoding="utf-8") if l.strip()]

hi_map = json.load(open("sft_dataset/hi_map.json")); hi_map = {v: k for k, v in hi_map.items()}
kn_map = json.load(open("sft_dataset/kn_map.json")); kn_map = {v: k for k, v in kn_map.items()}
kn_map["/ಸ್ಥಳ/ದೇಶ/ರಾಜಧಾನ"] = "/location/country/capital"
or_map = json.load(open("sft_dataset/or_map.json")); or_map = {v: k for k, v in or_map.items()}
tcy_map = json.load(open("sft_dataset/tcy_map.json")); tcy_map = {v: k for k, v in tcy_map.items()}

hi_all = load_jsonl("sft_dataset/hi_train.jsonl")
kn_all = load_jsonl("sft_dataset/kn_train.jsonl")
or_all = load_jsonl("sft_dataset/or_train.jsonl")
tcy_all = load_jsonl("sft_dataset/tcy_train.jsonl")

hi_train, hi_val = split_data(hi_all)
kn_train, kn_val = split_data(kn_all)
or_train, or_val = split_data(or_all, val_ratio=0.4)
tcy_train, tcy_val = split_data(tcy_all, val_ratio=0.4)

# ─── Build datasets ───
accelerator.print("Building datasets...")
en_train_ds = REGenDataset(en_train, tokenizer, args.en_max_length, name="en_train")
hi_train_ds = REGenDataset(hi_train, tokenizer, args.hi_max_length, label_map=hi_map, name="hi_train")
kn_train_ds = REGenDataset(kn_train, tokenizer, args.kn_max_length, label_map=kn_map, name="kn_train")
or_train_ds = REGenDataset(or_train, tokenizer, args.or_max_length, label_map=or_map, name="or_train")
tcy_train_ds = REGenDataset(tcy_train, tokenizer, args.tcy_max_length, label_map=tcy_map, name="tcy_train")

en_val_ds = REGenDataset(en_val, tokenizer, args.en_max_length, name="en_val")
hi_val_ds = REGenDataset(hi_val, tokenizer, args.hi_max_length, label_map=hi_map, name="hi_val")
kn_val_ds = REGenDataset(kn_val, tokenizer, args.kn_max_length, label_map=kn_map, name="kn_val")
or_val_ds = REGenDataset(or_val, tokenizer, args.or_max_length, label_map=or_map, name="or_val")
tcy_val_ds = REGenDataset(tcy_val, tokenizer, args.tcy_max_length, label_map=tcy_map, name="tcy_val")

# ─── Dataloaders with per-language batch sizes ───
en_loader = DataLoader(en_train_ds, batch_size=args.en_batch_size, shuffle=True, collate_fn=collate_pad, num_workers=2, pin_memory=True)
hi_loader = DataLoader(hi_train_ds, batch_size=args.hi_batch_size, shuffle=True, collate_fn=collate_pad, num_workers=2, pin_memory=True)
kn_loader = DataLoader(kn_train_ds, batch_size=args.kn_batch_size, shuffle=True, collate_fn=collate_pad, num_workers=2, pin_memory=True)
or_loader = DataLoader(or_train_ds, batch_size=args.or_batch_size, shuffle=True, collate_fn=collate_pad, num_workers=2, pin_memory=True)
tcy_loader = DataLoader(tcy_train_ds, batch_size=args.tcy_batch_size, shuffle=True, collate_fn=collate_pad, num_workers=2, pin_memory=True)

en_val_loader = DataLoader(en_val_ds, batch_size=args.en_batch_size, shuffle=False, collate_fn=collate_pad, num_workers=2, pin_memory=True)
hi_val_loader = DataLoader(hi_val_ds, batch_size=args.hi_batch_size, shuffle=False, collate_fn=collate_pad, num_workers=2, pin_memory=True)
kn_val_loader = DataLoader(kn_val_ds, batch_size=args.kn_batch_size, shuffle=False, collate_fn=collate_pad, num_workers=2, pin_memory=True)
or_val_loader = DataLoader(or_val_ds, batch_size=args.or_batch_size, shuffle=False, collate_fn=collate_pad, num_workers=2, pin_memory=True)
tcy_val_loader = DataLoader(tcy_val_ds, batch_size=args.tcy_batch_size, shuffle=False, collate_fn=collate_pad, num_workers=2, pin_memory=True)

# ─── Optimizer + scheduler ───
re_optimizer = AdamW(model.parameters(), lr=args.re_lr, weight_decay=0.01)


indic_per_group = sum(c for l, c in group_spec if l != "en")
batches_per_epoch = len(en_loader) + (len(en_loader) // 15) * indic_per_group
total_re_steps = batches_per_epoch * args.re_epochs // args.re_accumulation_steps
re_scheduler = CosineAnnealingLR(re_optimizer, T_max=total_re_steps, eta_min=1e-6)

# ─── Prepare with accelerator ───
model, re_optimizer, re_scheduler = accelerator.prepare(model, re_optimizer, re_scheduler)
en_loader, hi_loader, kn_loader, or_loader, tcy_loader = accelerator.prepare(
    en_loader, hi_loader, kn_loader, or_loader, tcy_loader
)
en_val_loader, hi_val_loader, kn_val_loader, or_val_loader, tcy_val_loader = accelerator.prepare(
    en_val_loader, hi_val_loader, kn_val_loader, or_val_loader, tcy_val_loader
)
indic_loaders = {"hi": hi_loader, "kn": kn_loader, "or": or_loader, "tcy": tcy_loader}

accelerator.print(f"\nRE training: {args.re_epochs} epochs, ~{batches_per_epoch} batches/epoch")
accelerator.print(f"Group: {group_spec}")

# ─── RE training loop ───
best_val_loss = float("inf")

for epoch in range(args.re_epochs):
    model.train()
    schedule = build_epoch_schedule(en_loader, indic_loaders, group_spec)
    accelerator.print(f"\nEpoch {epoch+1}/{args.re_epochs} — {len(schedule)} batches")

    total_loss = 0
    lang_counts = {}
    start = time.time()

    for step, (lang, batch) in enumerate(schedule):
        lang_counts[lang] = lang_counts.get(lang, 0) + 1

        with accelerator.accumulate(model):
            out = model(**batch)
            accelerator.backward(out.loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            re_optimizer.step()
            re_scheduler.step()
            re_optimizer.zero_grad()

        total_loss += out.loss.item()
        if step % 200 == 0:
            accelerator.print(f"  step {step}/{len(schedule)} loss={out.loss.item():.4f} "
                              f"lr={re_optimizer.param_groups[0]['lr']:.2e}")

    avg_loss = total_loss / len(schedule)
    accelerator.print(f"  Done in {time.time()-start:.0f}s — avg loss={avg_loss:.4f} — batches: {lang_counts}")

    # ─── Validation ───
    model.eval()
    val_losses = {}
    for name, vl in [("en", en_val_loader), ("hi", hi_val_loader), ("kn", kn_val_loader),
                      ("or", or_val_loader), ("tcy", tcy_val_loader)]:
        vloss, count = 0, 0
        for batch in vl:
            with torch.no_grad():
                out = model(**batch)
            vloss += out.loss.item()
            count += 1
        vloss_t = accelerator.gather(torch.tensor([vloss], device=accelerator.device)).sum().item()
        count_t = accelerator.gather(torch.tensor([count], device=accelerator.device)).sum().item()
        val_losses[name] = vloss_t / max(count_t, 1)
    accelerator.print(f"  Val losses: {' | '.join(f'{k}={v:.4f}' for k, v in val_losses.items())}")

    combined = sum(val_losses.values()) / len(val_losses)
    if combined < best_val_loss:
        best_val_loss = combined
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            os.makedirs(args.output_path, exist_ok=True)
            unwrapped.save_pretrained(os.path.join(args.output_path, "re_adapter"))
            tokenizer.save_pretrained(os.path.join(args.output_path, "tokenizer"))
            json.dump(LABEL_TO_SHORT, open(os.path.join(args.output_path, "label_to_short.json"), "w"))
            json.dump(SHORT_TO_LABEL, open(os.path.join(args.output_path, "short_to_label.json"), "w"))
        accelerator.print(f"  Saved best checkpoint (combined val loss={combined:.4f})")
    else:
        accelerator.print(f"  No improvement (best={best_val_loss:.4f})")
    accelerator.wait_for_everyone()

accelerator.print(f"\n[{args.run_name}] Done — Best combined val loss: {best_val_loss:.4f}")