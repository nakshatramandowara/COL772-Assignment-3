from torch.utils.data import Dataset
from torch import nn
import torch
import unicodedata
import json
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import os
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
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

def load_checkpoint(path, device, model_name="Qwen/Qwen2.5-1.5B"):
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"),local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    with open(os.path.join(path, "label2id.json")) as f:
        label2id = json.load(f)
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16,local_files_only=True).to(device)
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
    def __init__(self, examples, tokenizer, label2id, max_length, label_map=None, name=""):
        em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
        end_id = tokenizer.convert_tokens_to_ids("<end_of_text>")
        items = [(ex, j) for ex in examples for j in range(len(ex["relationMentions"]))]

        marked_texts = [add_entity_markers(ex, j) for ex, j in items]

        labels = []
        for ex, j in items:
            raw_label = ex["relationMentions"][j]["label"]
            if label_map:
                raw_label = label_map.get(raw_label, raw_label)
            labels.append(label2id[raw_label])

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
        print(f"[{name}] Skipped {skipped}/{len(items)} examples due to truncation")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class QwenClassifier(nn.Module):
    def __init__(self, base_model, d_model, num_classes, new_token_ids, tokenizer, head_type="linear"):
        super().__init__()
        self.base_model = base_model
        self.new_token_ids = new_token_ids
        self.og_vocab_size = base_model.config.vocab_size
        self.head_type = head_type

        base_embeds = base_model.get_input_embeddings().weight.data
        self.new_embeds = nn.Embedding(len(new_token_ids), d_model)
        with torch.no_grad():
            self.new_embeds.weight[0] = base_embeds[tokenizer.encode("[", add_special_tokens=False)[0]]
            self.new_embeds.weight[1] = base_embeds[tokenizer.encode("]", add_special_tokens=False)[0]]
            self.new_embeds.weight[2] = base_embeds[tokenizer.encode("(", add_special_tokens=False)[0]]
            self.new_embeds.weight[3] = base_embeds[tokenizer.encode(")", add_special_tokens=False)[0]]
            self.new_embeds.weight[4] = base_embeds[tokenizer.eos_token_id]

        if head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model, num_classes),
            )
        else:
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