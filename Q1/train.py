from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch import nn
import torch
import argparse
import torch.nn.functional as F
import json
import os
import unicodedata

def strip_accents(s):
    return "".join([c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)])

# ─── Config ───
model_name = "Qwen/Qwen2.5-1.5B"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─── Config (via Command Line Arguments) ───
parser = argparse.ArgumentParser(description="Train Qwen with LoRA for Relation Extraction")

parser.add_argument("--max_length", type=int, default=1024, help="Maximum token length for sequences")
parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
parser.add_argument("--num_epochs", type=int, default=5, help="Number of epochs to train")
parser.add_argument("--train_path", type=str, default="en_sft_dataset/train.jsonl")
parser.add_argument("--val_path", type=str, default="en_sft_dataset/valid.jsonl")
parser.add_argument("--label2id_path", type=str, default="output/label2id.json")
parser.add_argument("--output_path", type=str, default="output", help="Path to save the best model checkpoint")
# Parse the arguments
args = parser.parse_args()
max_length = args.max_length
batch_size = args.batch_size
num_epochs = args.num_epochs
# ─── Tokenizer + Model ───
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)

special_tokens = {"additional_special_tokens": ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]}
tokenizer.add_special_tokens(special_tokens)
model.resize_token_embeddings(len(tokenizer))

# ─── LoRA (PEFT freezes base weights automatically) ───
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

new_token_ids = tokenizer.convert_tokens_to_ids(
    ["[EM1]", "[/EM1]", "[EM2]", "[/EM2]", "<end_of_text>"]
)


# ─── Data ───
def add_entity_markers(data_point):
    text = strip_accents(data_point["sentText"])
    entity_1 = strip_accents(data_point["relationMentions"][0]["em1Text"])
    entity_2 = strip_accents(data_point["relationMentions"][0]["em2Text"])
    placeholder = "§§ENT*ITY§§"
    # If one entity contains the other, replace the longer one first
    if entity_1 in entity_2:
        # entity_1 is substring of entity_2 — replace entity_2 first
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
        self.examples = examples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
        self.end_id = tokenizer.convert_tokens_to_ids("<end_of_text>")

    def __len__(self):
        return len(self.examples)

    # def __getitem__(self, idx):
    #     ex = self.examples[idx]
    #     marked_text = add_entity_markers(ex)
    #     encoding = self.tokenizer(marked_text, truncation=True, max_length=self.max_length)

    #     input_ids = encoding["input_ids"]
    #     encoding["em2_close_position"] = input_ids.index(self.em2_close_id)
    #     encoding["end_position"] = input_ids.index(self.end_id)
    #     encoding["labels"] = self.label2id.get(ex["relationMentions"][0]["label"], 0)
    #     return encoding
    def __getitem__(self, idx):
        ex = self.examples[idx]
        marked_text = add_entity_markers(ex)
        encoding = self.tokenizer(marked_text, truncation=True, max_length=self.max_length)

        input_ids = encoding["input_ids"]

        if self.em2_close_id not in input_ids or self.end_id not in input_ids:
            print(f"\n[DEBUG idx={idx}]")
            print(f"  em1: {ex['relationMentions'][0]['em1Text']}")
            print(f"  em2: {ex['relationMentions'][0]['em2Text']}")
            print(f"  marked_text: {marked_text[:200]}")
            print(f"  num tokens: {len(input_ids)}, max_length: {self.max_length}")
            print(f"  em2_close_id={self.em2_close_id} in ids: {self.em2_close_id in input_ids}")
            print(f"  end_id={self.end_id} in ids: {self.end_id in input_ids}")
            # Decode back to see what the model actually sees
            print(f"  decoded: {self.tokenizer.decode(input_ids[:50])}...")
            print(f"  last 20 tokens decoded: {self.tokenizer.decode(input_ids[-20:])}")
            raise ValueError(f"Marker token missing at idx={idx}")

        encoding["em2_close_position"] = input_ids.index(self.em2_close_id)
        encoding["end_position"] = input_ids.index(self.end_id)
        encoding["labels"] = self.label2id.get(ex["relationMentions"][0]["label"], 0)
        return encoding 
        


# ─── Model ───
class QwenClassifier(nn.Module):
    def __init__(self, base_model, d_model, num_classes, new_token_ids):
        super().__init__()
        self.base_model = base_model
        self.new_token_ids = new_token_ids
        self.og_vocab_size = base_model.config.vocab_size-len(new_token_ids)
        self.new_embeds = nn.Embedding(len(new_token_ids), d_model)
        nn.init.normal_(self.new_embeds.weight, std=0.02)
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, batch):
        input_ids,attention_mask = batch["input_ids"], batch["attention_mask"]

        sentence_embeds = self.base_model.get_input_embeddings()(input_ids).detach().clone()
        #tracking only new token embeddings for gradient updates, not base embeddings by using.detach()

        is_new_token = (input_ids>=self.og_vocab_size)

        local_indices = input_ids[is_new_token]-self.og_vocab_size
        to_learn_embeds = self.new_embeds(local_indices)
        sentence_embeds[is_new_token] = to_learn_embeds.to(sentence_embeds.dtype)

        outputs = self.base_model(
            inputs_embeds=sentence_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[-1]

        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        em2_vectors = hidden_states[batch_indices, batch["em2_close_position"]]
        end_vectors = hidden_states[batch_indices, batch["end_position"]]

        pooled_representation = torch.cat([em2_vectors, end_vectors], dim=-1)
        return self.classifier(pooled_representation.float())#return forward pass of classifier head


# ─── Load Data ───

def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

train_data = load_jsonl(args.train_path)
val_data = load_jsonl(args.val_path)
print(f"Loaded {len(train_data)} training examples.")
print(f"Loaded {len(val_data)} validation examples.")
label2id = json.load(open(args.label2id_path, "r"))

train_dataset = REDataset(train_data, tokenizer, label2id, max_length=max_length)
val_dataset = REDataset(val_data, tokenizer, label2id, max_length=max_length)
collator = DataCollatorWithPadding(tokenizer=tokenizer)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator)

# ─── Init Classifier ───
clf = QwenClassifier(
    base_model=model,
    d_model=model.config.hidden_size,
    num_classes=len(label2id),
    new_token_ids=new_token_ids,
).to(device)

optimizer = AdamW([
    {"params": clf.base_model.parameters(), "lr": 2e-4},     # LoRA params (base already frozen by PEFT)
    {"params": clf.new_embeds.parameters(), "lr": 1e-4},
    {"params": clf.classifier.parameters(), "lr": 1e-3},
], weight_decay=0.01)

scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader))

def run_epoch(clf, loader, device, optimizer=None, scheduler=None):
    is_training = optimizer is not None
    clf.train() if is_training else clf.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_training):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = clf(batch)
            loss = F.cross_entropy(logits, batch["labels"])

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clf.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=-1) == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

    return total_loss / len(loader), correct / total

# ─── Save ───
def save_checkpoint(clf, tokenizer, label2id, path):
    os.makedirs(path, exist_ok=True)
    clf.base_model.save_pretrained(os.path.join(path, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
    torch.save({
        "new_embeds": clf.new_embeds.state_dict(),
        "classifier": clf.classifier.state_dict(),
        "new_token_ids": clf.new_token_ids,
    }, os.path.join(path, "head.pt"))
    json.dump(label2id, open(os.path.join(path, "label2id.json"), "w"))

best_val_acc = 0.0
for epoch in range(num_epochs):
    train_loss, train_acc = run_epoch(clf, train_loader, device, optimizer, scheduler)
    val_loss, val_acc = run_epoch(clf, val_loader, device)

    print(f"Epoch {epoch+1}/{num_epochs} — "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} — "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_checkpoint(clf, tokenizer, args.output_path, label2id)
        print(f"  Saved best model (val_acc={val_acc:.4f})")

# ─── Load ───
def load_checkpoint(path, label2id, device):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
    base.resize_token_embeddings(len(tok))
    lora_model = PeftModel.from_pretrained(base, os.path.join(path, "lora_adapter"))

    head_ckpt = torch.load(os.path.join(path, "head.pt"), map_location=device)
    clf = QwenClassifier(
        lora_model, base.config.hidden_size,
        num_classes=len(label2id),
        new_token_ids=head_ckpt["new_token_ids"],
    ).to(device)
    clf.new_embeds.load_state_dict(head_ckpt["new_embeds"])
    clf.classifier.load_state_dict(head_ckpt["classifier"])
    return clf, tok
