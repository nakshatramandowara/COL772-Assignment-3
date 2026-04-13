
# ─── Utilities ───
import json
import unicodedata
import random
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
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def add_entity_markers(data_point, index,e1_markers=None, e2_markers=None,suffix=None):
    text = data_point["sentText"]
    e1 = data_point["relationMentions"][index]["em1Text"]
    e2 = data_point["relationMentions"][index]["em2Text"]
    if e1 not in text or e2 not in text:
        text, e1, e2 = strip_accents(text), strip_accents(e1), strip_accents(e2)
    placeholder = "§§EN1*I2Y§§"
    if e1 in e2:
        text = text.replace(e2, placeholder, 1)
        text = text.replace(e1, f"{e1_markers[0]}{e1}{e1_markers[1]}", 1)
        text = text.replace(placeholder, f"{e2_markers[0]}{e2}{e2_markers[1]}")
    elif e2 in e1:
        text = text.replace(e1, placeholder, 1)
        text = text.replace(e2, f"{e2_markers[0]}{e2}{e2_markers[1]}", 1)
        text = text.replace(placeholder, f"{e1_markers[0]}{e1}{e1_markers[1]}")
    else:
        text = text.replace(e1, f"{e1_markers[0]}{e1}{e1_markers[1]}", 1)
        text = text.replace(e2, f"{e2_markers[0]}{e2}{e2_markers[1]}", 1)
    if(suffix):
        text = text +" " + suffix
    return text

def split_data(data, val_ratio=0.2, seed=42):
    random.seed(seed)
    data = data.copy()
    random.shuffle(data)
    split = int(len(data) * (1 - val_ratio))
    return data[:split], data[split:]

def load_label_map(lang,invert=True):
    if lang == "en":
        return {}
    #load eng:lang map
    label_map = json.load(open(f"../sft_dataset/{lang}_map.json", encoding="utf-8"))
    if lang == "kn":  # fix known typo in provided map
        label_map["/location/country/capital"] = "/ಸ್ಥಳ/ದೇಶ/ರಾಜಧಾನ"
    if invert:
        label_map = {v: k for k, v in label_map.items()}
    
    return label_map
