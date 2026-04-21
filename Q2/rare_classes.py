import json
from Q2.common import load_jsonl2, load_label_map
train_data = load_jsonl2("en_sft_dataset/train.jsonl")
val_data = load_jsonl2("en_sft_dataset/valid.jsonl")
joined = train_data + val_data
rare_classes=[]
for entry in joined:
    for rm in entry.get("relationMentions", []):
        label = rm["label"]
        if label.startswith("/sports") or label=="people/person/profession" or label=="business/company/industry":
            rare_classes.append(entry)
print(len(rare_classes))
with open("en_sft_dataset/rare_classes_small.jsonl", "w") as f:
    for entry in rare_classes[:150]:
        f.write(json.dumps(entry) + "\n")