from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from accelerate import Accelerator
from datasets import load_dataset
import torch
import torch.nn.functional as F
import argparse
import os
import sys

# Adds the parent directory (A) to the search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Q1.util import load_jsonl2
import time
import json
import random
import unicodedata

LABEL_TO_SHORT = {
        "/location/location/contains":                        "PLACE_CONTAINS_PLACE",
        "/location/country/capital":                          "COUNTRY_HAS_CAPITAL",
        "/location/administrative_division/country":          "REGION_IN_COUNTRY",
        "/location/country/administrative_divisions":         "COUNTRY_HAS_REGION",
        "/location/neighborhood/neighborhood_of":             "NEIGHBORHOOD_IN_CITY",
        "/people/person/nationality":                         "PERSON_CITIZEN_OF",
        "/people/person/place_lived":                         "PERSON_LIVED_IN",
        "/people/person/place_of_birth":                      "PERSON_BORN_IN",
        "/people/deceased_person/place_of_death":              "PERSON_DIED_IN",
        "/people/person/children":                            "PERSON_PARENT_OF",
        "/people/person/profession":                          "PERSON_HAS_PROFESSION",
        "/people/person/religion":                            "PERSON_HAS_RELIGION",
        "/people/person/ethnicity":                           "PERSON_HAS_ETHNICITY",
        "/people/ethnicity/people":                           "ETHNICITY_INCLUDES_PERSON",
        "/people/ethnicity/geographic_distribution":          "ETHNICITY_IN_REGION",
        "/business/person/company":                           "PERSON_WORKS_AT",
        "/business/company/founders":                         "COMPANY_FOUNDED_BY",
        "/business/company/place_founded":                    "COMPANY_FOUNDED_IN",
        "/business/company_shareholder/major_shareholder_of": "INVESTOR_INVESTS_IN",
        "/business/company/major_shareholders":               "COMPANY_HAS_INVESTOR",
        "/business/company/advisors":                         "COMPANY_HAS_ADVISOR",
        "/business/company/industry":                         "COMPANY_IN_INDUSTRY",
        "/sports/sports_team_location/teams":                 "CITY_HOSTS_TEAM",
        "/sports/sports_team/location":                       "TEAM_PLAYS_IN",
    }
    # LABEL_TO_SHORT = {
    #     "/location/location/contains": "A_contains_B",
    #     "/people/person/nationality": "A_citizen_of_B",
    #     "/location/country/capital": "A_capital_is_B",
    #     "/people/person/place_lived": "A_lived_in_B",
    #     "/location/administrative_division/country": "A_division_of_B",
    #     "/location/country/administrative_divisions": "A_has_division_B",
    #     "/business/person/company": "A_works_at_B",
    #     "/location/neighborhood/neighborhood_of": "A_neighborhood_of_B",
    #     "/people/person/place_of_birth": "A_born_in_B",
    #     "/people/deceased_person/place_of_death": "A_died_in_B",
    #     "/business/company/founders": "A_founded_by_B",
    #     "/people/person/children": "A_parent_of_B",
    #     "/business/company/place_founded": "A_founded_in_B",
    #     "/business/company_shareholder/major_shareholder_of": "A_invests_in_B",
    #     "/business/company/major_shareholders": "A_investor_is_B",
    #     "/sports/sports_team_location/teams": "A_hosts_team_B",
    #     "/sports/sports_team/location": "A_plays_in_B",
    #     "/people/person/religion": "A_religion_B",
    #     "/people/ethnicity/geographic_distribution": "A_ethnicity_in_B",
    #     "/business/company/advisors": "A_advisor_is_B",
    #     "/people/person/ethnicity": "A_ethnicity_B",
    #     "/people/ethnicity/people": "A_ethnicity_of_B",
    #     "/people/person/profession": "A_profession_B",
    #     "/business/company/industry": "A_industry_B",
    # }
SHORT_TO_LABEL = {v: k for k, v in LABEL_TO_SHORT.items()}

if __name__ == '__main__':
    model_name = "Qwen/Qwen2.5-1.5B"
    group_spec = [("en", 15), ("hi", 2), ("kn", 2), ("or", 1), ("tcy", 1)]

    parser = argparse.ArgumentParser()
    parser.add_argument("--clm_batch_size", type=int, default=5)
    parser.add_argument("--clm_epochs", type=int, default=1)
    parser.add_argument("--clm_lr", type=float, default=2e-4)
    parser.add_argument("--clm_max_length", type=int, default=300)
    parser.add_argument("--clm_lora_layers", type=int, default=28)
    parser.add_argument("--clm_accumulation_steps", type=int, default=2)
    parser.add_argument("--re_epochs", type=int, default=3)
    parser.add_argument("--re_lr", type=float, default=1e-4)
    parser.add_argument("--re_lora_layers", type=int, default=14)
    parser.add_argument("--re_accumulation_steps", type=int, default=1)
    parser.add_argument("--re_label_smoothing", type=float, default=0.1)
    parser.add_argument("--output_path", type=str, default="output_q2")
    parser.add_argument("--run_name", type=str, default="task2")
    args = parser.parse_args()

    # Per-language configs: (batch_size, max_length, train_path, map_path, val_ratio)
    LANG_CONFIG = {
        "en":  {"bs": 10, "ml": 192, "train": "sft_dataset/en_sft_dataset/train.jsonl", "val": "sft_dataset/en_sft_dataset/valid.jsonl", "map": None, "val_ratio": None},
        "hi":  {"bs": 5, "ml": 448, "train": "sft_dataset/hi_train.jsonl",  "map": "sft_dataset/hi_map.json",  "val_ratio": 0.2},
        "kn":  {"bs": 5,  "ml": 532, "train": "sft_dataset/kn_train.jsonl",  "map": "sft_dataset/kn_map.json",  "val_ratio": 0.2},
        "or":  {"bs": 5,  "ml": 552, "train": "sft_dataset/or_train.jsonl",  "map": "sft_dataset/or_map.json",  "val_ratio": 0.2},
        "tcy": {"bs": 5,  "ml": 512, "train": "sft_dataset/tcy_train.jsonl", "map": "sft_dataset/tcy_map.json", "val_ratio": 0.2},
    }
    


# ─── Utilities ───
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
        text = text.replace(e1, f"@{e1}@", 1)
        text = text.replace(placeholder, f"#{e2}#")
    elif e2 in e1:
        text = text.replace(e1, placeholder, 1)
        text = text.replace(e2, f"#{e2}#", 1)
        text = text.replace(placeholder, f"@{e1}@")
    else:
        text = text.replace(e1, f"@{e1}@", 1)
        text = text.replace(e2, f"#{e2}#", 1)
    return text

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

def build_lora_targets(num_layers, start_layer, include_mlp=True):
    targets = []
    for i in range(start_layer, num_layers):
        targets.extend([f"model.layers.{i}.self_attn.q_proj", f"model.layers.{i}.self_attn.v_proj"])
        if include_mlp:
            targets.extend([f"model.layers.{i}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")])
    return targets

def make_collate_pad(pad_id):
    def collate_pad(batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros(bs, max_len, dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            input_ids[i, :L] = b["input_ids"]
            attention_mask[i, :L] = b["attention_mask"]
            labels[i, :L] = b["labels"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate_pad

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

# ─── Datasets ───
class PreChunkedDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks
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
                short_label = LABEL_TO_SHORT.get(label, "NA")
                marked = add_entity_markers(dp, i)
                prompt_ids = tokenizer.encode(f"Sentence: {marked}\nRelation:", add_special_tokens=False)
                target_ids = tokenizer.encode(f" {short_label}", add_special_tokens=False) + [tokenizer.eos_token_id]
                if len(prompt_ids) + len(target_ids) > max_length:
                    skipped += 1
                    continue
                self.data.append({"input_ids": prompt_ids + target_ids, "labels": [-100] * len(prompt_ids) + target_ids})
        print(f"  {name}: {len(self.data)} examples ({skipped} skipped)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return {
            "input_ids": torch.tensor(d["input_ids"], dtype=torch.long),
            "attention_mask": torch.ones(len(d["input_ids"]), dtype=torch.long),
            "labels": torch.tensor(d["labels"], dtype=torch.long),
        }


# ═══════════════════════════════════════════
# PHASE 1: CLM pretraining on Oriya + Tulu
# ═══════════════════════════════════════════
if __name__ == '__main__':
    clm_adapter_path = os.path.join(args.output_path, "clm_adapter")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=args.clm_accumulation_steps)
    if os.path.exists(clm_adapter_path):
        accelerator.print(f"\n{'='*50}\nPHASE 1: Loading existing CLM adapter from {clm_adapter_path}\n{'='*50}")
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base_model, clm_adapter_path)
        model = model.merge_and_unload()
        accelerator.print("  Merged CLM adapter into base weights")
    else:
        # ... existing Phase 1 training code stays exactly as-is ...

        # Tokenize, chunk, and balance Or/Tcy
        lang_chunks = {}
        for lang in ["or", "tcy"]:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train")
            if(len(ds)>5000):
                print(f"  Original {lang} dataset size: {len(ds)} articles")
                ds = ds.select(range(3000))
            all_ids = []
            for article in ds:
                if len(article["text"]) > 100:
                    all_ids.extend(tokenizer.encode(article["text"], add_special_tokens=False) + [tokenizer.eos_token_id])
            lang_chunks[lang] = [all_ids[i:i + args.clm_max_length]
                                for i in range(0, len(all_ids) - args.clm_max_length + 1, args.clm_max_length)]
            accelerator.print(f"  {lang}: {len(lang_chunks[lang])} chunks")

        wiki_dataset = PreChunkedDataset(lang_chunks["or"] + lang_chunks["tcy"])
        accelerator.print(f"  Total chunks: {len(wiki_dataset)}")
        del lang_chunks

        wiki_loader = DataLoader(wiki_dataset, batch_size=args.clm_batch_size, shuffle=True, num_workers=2, pin_memory=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16,attn_implementation="sdpa")

        clm_lora_config = LoraConfig(
            r=8, lora_alpha=16, bias="none", task_type="CAUSAL_LM", lora_dropout=0.05,
            target_modules=build_lora_targets(28, 28 - args.clm_lora_layers, include_mlp=True),
        )
        model = get_peft_model(model, clm_lora_config)
        # model.gradient_checkpointing_enable()
        if accelerator.is_main_process:
            model.print_trainable_parameters()

        clm_optimizer = AdamW(model.parameters(), lr=args.clm_lr, weight_decay=0.01)
        clm_scheduler = CosineAnnealingLR(clm_optimizer,
            T_max=len(wiki_loader) * args.clm_epochs // args.clm_accumulation_steps, eta_min=1e-6)

        model, clm_optimizer, wiki_loader, clm_scheduler = accelerator.prepare(
            model, clm_optimizer, wiki_loader, clm_scheduler)

        for epoch in range(args.clm_epochs):
            model.train()
            total_loss, start = 0, time.time()
            for step, batch in enumerate(wiki_loader):
                with accelerator.accumulate(model):
                    out = model(**batch)
                    accelerator.backward(out.loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    clm_optimizer.step(); clm_scheduler.step(); clm_optimizer.zero_grad()
                total_loss += out.loss.item()
                if step % 100 == 0:
                    accelerator.print(f"  step {step}/{len(wiki_loader)} loss={out.loss.item():.4f} lr={clm_optimizer.param_groups[0]['lr']:.2e}")
            accelerator.print(f"  CLM epoch {epoch+1} done in {time.time()-start:.0f}s — avg loss={total_loss/len(wiki_loader):.4f}")

        # Save CLM adapter, merge into base
        accelerator.wait_for_everyone()
        model = accelerator.unwrap_model(model)
        if accelerator.is_main_process:
            os.makedirs(args.output_path, exist_ok=True)
            model.save_pretrained(os.path.join(args.output_path, "clm_adapter"))
            tokenizer.save_pretrained(os.path.join(args.output_path, "tokenizer"))
            accelerator.print(f"  Saved CLM adapter")

        model = model.merge_and_unload()
        accelerator.print(f"  Merged CLM adapter into base weights")
        del wiki_loader, wiki_dataset, clm_optimizer, clm_scheduler
        torch.cuda.empty_cache()


    # ═══════════════════════════════════════════
    # PHASE 2: RE generation fine-tuning
    # ═══════════════════════════════════════════
    accelerator.gradient_accumulation_steps = args.re_accumulation_steps
    accelerator.print(f"\n{'='*50}\nPHASE 2: RE Generation Fine-tuning\n{'='*50}")

    re_lora_config = LoraConfig(
        r=16, lora_alpha=32, bias="none", task_type="CAUSAL_LM", lora_dropout=0.05,
        target_modules=build_lora_targets(28, 28 - args.re_lora_layers, include_mlp=True),
    )
    model = get_peft_model(model, re_lora_config)
    model.gradient_checkpointing_enable()
    if accelerator.is_main_process:
        model.print_trainable_parameters()

    # Load data + build datasets/loaders in one pass
    accelerator.print("Loading RE data...")
    collate_fn = make_collate_pad(tokenizer.eos_token_id)
    train_loaders, val_loaders = {}, {}

    for lang, cfg in LANG_CONFIG.items():
        
        # Load label map
        label_map = None
        if cfg["map"]:
            label_map = json.load(open(cfg["map"]))
            label_map = {v: k for k, v in label_map.items()}
            if lang == "kn":  # fix known typo in provided map
                label_map["/ಸ್ಥಳ/ದೇಶ/ರಾಜಧಾನ"] = "/location/country/capital"

        # Load and split data
        if cfg.get("val"):  # English has explicit val split
            train_raw = load_jsonl(cfg["train"])
            val_raw = load_jsonl(cfg["val"])
        else:
            all_raw = load_jsonl2(cfg["train"])
            train_raw, val_raw = split_data(all_raw, val_ratio=cfg["val_ratio"])

        train_ds = REGenDataset(train_raw, tokenizer, cfg["ml"], label_map=label_map, name=f"{lang}_train")
        val_ds = REGenDataset(val_raw, tokenizer, cfg["ml"], label_map=label_map, name=f"{lang}_val")

        train_loaders[lang] = DataLoader(train_ds, batch_size=cfg["bs"], shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
        val_loaders[lang] = DataLoader(val_ds, batch_size=cfg["bs"], shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    # Print effective group spec
    total_samples = sum(LANG_CONFIG[l]["bs"] * c for l, c in group_spec)
    accelerator.print(f"\nEffective group spec ({total_samples} samples/group):")
    for lang, count in group_spec:
        bs = LANG_CONFIG[lang]["bs"]
        accelerator.print(f"  {lang}: {count} × {bs} = {bs*count} samples ({100*bs*count/total_samples:.1f}%)")

    # Optimizer + scheduler
    re_optimizer = AdamW(model.parameters(), lr=args.re_lr, weight_decay=0.01)
    en_count = next(c for l, c in group_spec if l == "en")
    indic_per_group = sum(c for l, c in group_spec if l != "en")
    en_loader = train_loaders["en"]
    batches_per_epoch = len(en_loader) + (len(en_loader) // en_count) * indic_per_group
    total_re_steps = batches_per_epoch * args.re_epochs // args.re_accumulation_steps
    re_scheduler = CosineAnnealingLR(re_optimizer, T_max=total_re_steps, eta_min=1e-6)

    # Prepare
    model, re_optimizer, re_scheduler = accelerator.prepare(model, re_optimizer, re_scheduler)
    train_loaders = {lang: accelerator.prepare(ldr) for lang, ldr in train_loaders.items()}
    val_loaders = {lang: accelerator.prepare(ldr) for lang, ldr in val_loaders.items()}
    indic_loaders = {lang: ldr for lang, ldr in train_loaders.items() if lang != "en"}

    accelerator.print(f"\nRE training: {args.re_epochs} epochs, ~{batches_per_epoch} batches/epoch, {total_re_steps} optimizer steps")

    # Training loop
    best_val_loss = float("inf")
    # --- NEW CODE ---
    for epoch in range(args.re_epochs):
        model.train()
        schedule = build_epoch_schedule(train_loaders["en"], indic_loaders, group_spec)
        accelerator.print(f"\nEpoch {epoch+1}/{args.re_epochs} — {len(schedule)} batches")

        total_loss, lang_counts, start = 0, {}, time.time()
        
        # Initialize dataloader iterators for this epoch
        loader_iters = {lang: iter(ldr) for lang, ldr in train_loaders.items()}

        for step, lang in enumerate(schedule):
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            
            # Safely fetch the next batch, resetting the iterator if it runs out
            try:
                batch = next(loader_iters[lang])
            except StopIteration:
                loader_iters[lang] = iter(train_loaders[lang])
                batch = next(loader_iters[lang])

            with accelerator.accumulate(model):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = batch["labels"][..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    label_smoothing=args.re_label_smoothing,
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                re_optimizer.step(); re_scheduler.step(); re_optimizer.zero_grad()
            total_loss += loss.item()
            if step % 200 == 0:
                accelerator.print(f"  step {step}/{len(schedule)} loss={loss.item():.4f} lr={re_optimizer.param_groups[0]['lr']:.2e}")

        accelerator.print(f"  Done in {time.time()-start:.0f}s — avg loss={total_loss/len(schedule):.4f} — batches: {lang_counts}")

        # Validation
        model.eval()
        val_losses = {}
        for lang, vl in val_loaders.items():
            vloss, count = 0, 0
            for batch in vl:
                with torch.no_grad():
                    vloss += model(**batch).loss.item()
                count += 1
            val_losses[lang] = accelerator.gather_for_metrics(
                torch.tensor([vloss / max(count, 1)], device=accelerator.device)).mean().item()
        accelerator.print(f"  Val: {' | '.join(f'{k}={v:.4f}' for k, v in val_losses.items())}")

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
            accelerator.print(f"  Saved best (val loss={combined:.4f})")
        else:
            accelerator.print(f"  No improvement (best={best_val_loss:.4f})")
        accelerator.wait_for_everyone()

    accelerator.print(f"\n[{args.run_name}] Done — Best combined val loss: {best_val_loss:.4f}")