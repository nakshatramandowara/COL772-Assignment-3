import torch
import unicodedata
from torch.utils.data import Dataset
from torch import nn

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

class REDataset(Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length,label_map=None,name=""):
        em2_close_id = tokenizer.convert_tokens_to_ids("[/EM2]")
        end_id = tokenizer.convert_tokens_to_ids("<end_of_text>")
        items = [(ex, j) for ex in examples for j in range(len(ex["relationMentions"]))]

        marked_texts = [add_entity_markers(ex, j) for ex, j in items]
        if label_map is not None:
            labels = [label2id[label_map[ex["relationMentions"][j]["label"]]] for ex, j in items]
        else:
            labels = [label2id[ex["relationMentions"][j]["label"]] for ex, j in items]

        # Filter out empty/whitespace-only texts that crash the fast tokenizer
        valid = [(i, t) for i, t in enumerate(marked_texts) if t.strip()]
        if len(valid) < len(marked_texts):
            print(f"Warning: filtered {len(marked_texts) - len(valid)} empty texts")
        valid_indices, valid_texts = zip(*valid) if valid else ([], [])
        valid_texts = list(valid_texts)

        encodings = tokenizer(valid_texts, truncation=True, max_length=max_length, padding=False)
        self.data = []
        skipped = 0
        for enc_i, orig_i in enumerate(valid_indices):
            ids = encodings["input_ids"][enc_i]
            try:
                em2_pos = ids.index(em2_close_id)
                end_pos = ids.index(end_id)
            except ValueError:
                skipped += 1
                continue
            self.data.append({
                "input_ids": ids,
                "attention_mask": encodings["attention_mask"][enc_i],
                "em2_close_position": em2_pos,
                "end_position": end_pos,
                "labels": labels[orig_i],
            })
        print(f"Skipped {skipped} examples due to truncation. name is {name}" )
       

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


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
        is_new = (input_ids >= self.og_vocab_size)
        safe_ids = torch.where(is_new, torch.zeros_like(input_ids), input_ids)
        embeds = self.base_model.get_input_embeddings()(safe_ids).detach()

        local_idx = torch.clamp(input_ids - self.og_vocab_size, min=0)
        new_emb = self.new_embeds(local_idx)
        embeds = torch.where(is_new.unsqueeze(-1), new_emb.to(embeds.dtype), embeds)

        hidden = self.base_model(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state

        b = torch.arange(hidden.size(0), device=hidden.device)
        pooled = torch.cat([hidden[b, em2_close_position], hidden[b, end_position]], dim=-1)
        return self.classifier(pooled.float())
