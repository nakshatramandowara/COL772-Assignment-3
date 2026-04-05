"""
Task 3: In-Context Learning for Cross-Lingual Relation Extraction
Uses Llama-3.1-8B-Instruct via vLLM or HF Transformers with FAISS-based example retrieval
for target language, and a curated "Golden Set" for English fallback examples.
Natural language labels with constrained decoding for reliable output.
"""

import json
import argparse
import os
import random
import numpy as np
import faiss
from difflib import get_close_matches, SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

random.seed(42)

# ─── Config ───

# Natural language label mapping: ontology path <-> descriptive phrase
LABEL_TO_SIMPLE = {
    "NA":                                                "none",
    "/location/location/contains":                       "A contains B",
    "/people/person/nationality":                        "A has nationality B",
    "/location/country/capital":                         "A has capital B",
    "/people/person/place_lived":                        "A lives in B",
    "/location/administrative_division/country":         "A is subdivision of B",
    "/location/country/administrative_divisions":        "A has subdivision B",
    "/business/person/company":                          "A works for B",
    "/location/neighborhood/neighborhood_of":            "A is neighborhood of B",
    "/people/person/place_of_birth":                     "A was born in B",
    "/people/deceased_person/place_of_death":            "A died in B",
    "/business/company/founders":                        "A was founded by B",
    "/people/person/children":                           "A has child B",
    "/business/company/place_founded":                   "A was founded in B",
    "/business/company_shareholder/major_shareholder_of":"A invests in B",
    "/business/company/major_shareholders":              "A is funded by B",
    "/sports/sports_team_location/teams":                "A hosts team B",
    "/sports/sports_team/location":                      "A is based in B",
    "/people/person/religion":                           "A has religion B",
    "/people/ethnicity/geographic_distribution":         "A is distributed in B",
    "/business/company/advisors":                        "A has advisor B",
    "/people/person/ethnicity":                          "A has ethnicity B",
    "/people/ethnicity/people":                          "A is ethnicity of B",
    "/people/person/profession":                         "A has profession B",
    "/business/company/industry":                        "A is in industry B",
}
SIMPLE_TO_LABEL = {v: k for k, v in LABEL_TO_SIMPLE.items()}
SIMPLE_LABELS = list(SIMPLE_TO_LABEL.keys())

parser = argparse.ArgumentParser()
parser.add_argument("lang", type=str, choices=["en", "hi", "kn", "or", "tcy"])
parser.add_argument("--test_file", type=str, default="en_sft_dataset/valid.jsonl")
parser.add_argument("--output_dir", type=str, default="Q3/outputs")
parser.add_argument("--data_dir", type=str, default="sft_dataset")
parser.add_argument("--num_demos", type=int, default=10)
parser.add_argument("--max_en_demos", type=int, default=4)
parser.add_argument("--tensor_parallel", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
parser.add_argument("--backend", type=str, default="vllm", choices=["vllm", "hf"])

args = parser.parse_args()
MODEL_NAME = args.model_name
if not os.path.exists(args.test_file):
    raise FileNotFoundError(f"Test file not found: {args.test_file}")


# ─── English Golden Set (top-6 frequent labels) ───
golden_en_demos = [
    {
        "sentence": "The devastating earthquake destroyed several rural mountain villages in Sichuan Province, China, leaving hundreds of thousands of residents without power.",
        "em1": "China",
        "em2": "Sichuan Province",
        "label": "A contains B",
    },
    {
        "sentence": "The retrospective at the Museum of Modern Art prominently features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera",
        "em2": "Mexico",
        "label": "A has nationality B",
    },
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats emerged early Tuesday morning to announce a tentative bilateral trade agreement.",
        "em1": "Japan",
        "em2": "Tokyo",
        "label": "A has capital B",
    },
    {
        "sentence": "Before ascending to the presidency, Barack Obama spent his formative years working as a community organizer on the South Side of Chicago.",
        "em1": "Barack Obama",
        "em2": "Chicago",
        "label": "A lives in B",
    },
    {
        "sentence": "The agricultural subsidies proposed by the European Union sparked fierce protests across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria",
        "em2": "Germany",
        "label": "A is subdivision of B",
    },
    {
        "sentence": "The sweeping financial regulations were heavily criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during a television interview.",
        "em1": "Jamie Dimon",
        "em2": "JPMorgan Chase",
        "label": "A works for B",
    },
]


# ─── Label Maps ───
def load_label_map(path):
    with open(path) as f:
        return json.load(f)

LANG_MAP_FILES = {
    "hi": "hi_map.json",
    "kn": "kn_map.json",
    "or": "or_map.json",
    "tcy": "tcy_map.json",
}

if args.lang == "en":
    en_to_lang = {}
    lang_to_en = {}
else:
    en_to_lang = load_label_map(os.path.join(args.data_dir, LANG_MAP_FILES[args.lang]))
    lang_to_en = {v: k for k, v in en_to_lang.items()}


# ─── Data Loading ───
def load_jsonl(path):
    if not os.path.exists(path):
        return []
    results = []
    with open(path, encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            try:
                return json.load(f)
            except json.JSONDecodeError:
                pass
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return results


def flatten_to_pairs(data, label_map=None):
    pairs = []
    for entry in data:
        sent = entry["sentText"]
        for rm in entry.get("relationMentions", []):
            label = rm.get("label", "NA")
            if label_map:
                label = label_map.get(label, label)
            simple = LABEL_TO_SIMPLE.get(label, "none")
            pairs.append({
                "sentence": sent,
                "em1": rm["em1Text"],
                "em2": rm["em2Text"],
                "label": simple,
            })
    return pairs


LANG_TRAIN_FILES = {
    "hi": "hi_train.jsonl",
    "kn": "kn_train.jsonl",
    "or": "or_train.jsonl",
    "tcy": "tcy_train.jsonl",
}

if args.lang == "en":
    lang_data = load_jsonl(os.path.join("en_sft_dataset", "train.jsonl"))
    lang_demos = flatten_to_pairs(lang_data)
else:
    lang_data = load_jsonl(os.path.join(args.data_dir, LANG_TRAIN_FILES[args.lang]))
    lang_demos = flatten_to_pairs(lang_data, label_map=lang_to_en)

if len(lang_demos) > 5000:
    lang_demos = random.sample(lang_demos, 5000)

print(f"Demo pool: {len(lang_demos)} {args.lang} + {len(golden_en_demos)} golden en")


# ─── FAISS Index (Target Language Only) ───
print("Building FAISS index for target language...")
if lang_demos:
    lang_sentences = [d["sentence"] for d in lang_demos]
    vectorizer = TfidfVectorizer(
        max_features=10000,
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
    )
    lang_features = vectorizer.fit_transform(lang_sentences)
    lang_dense = np.ascontiguousarray(lang_features.toarray(), dtype=np.float32)
    faiss.normalize_L2(lang_dense)
    lang_index = faiss.IndexFlatIP(lang_dense.shape[1])
    lang_index.add(lang_dense)
else:
    vectorizer = None
    lang_index = None
print("FAISS index ready.")


# ─── Build label description block for system prompt ───
LABEL_DESC_BLOCK = "\n".join(f"- {simple}" for simple in SIMPLE_LABELS)

SYSTEM_PROMPT = f"""You are a precise relation extraction system.
Given a sentence, Entity 1 (A), and Entity 2 (B), output the relation from A to B.

Valid relation labels (A = Entity 1, B = Entity 2):
{LABEL_DESC_BLOCK}

RULES:
1. A and B refer to Entity 1 and Entity 2 respectively. The relation is ALWAYS from A to B.
   Example: If A is "USA" and B is "Texas", the answer is "A contains B".
   Example: If A is "Texas" and B is "USA", the answer is "A is subdivision of B".
2. If no clear relation exists, output: none
3. Output ONLY one of the valid labels above, exactly as written."""


def build_prompt(test_sentence, em1, em2, demos):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for demo in demos:
        user_msg = f'Sentence: "{demo["sentence"]}"\nEntity 1 (A): {demo["em1"]}\nEntity 2 (B): {demo["em2"]}'
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": demo["label"]})

    test_msg = f'Sentence: "{test_sentence}"\nEntity 1 (A): {em1}\nEntity 2 (B): {em2}'
    messages.append({"role": "user", "content": test_msg})

    return messages


# ─── Post-Processing (fallback for HF backend without constrained decoding) ───
def enforce_label(raw_output):
    """Map raw model output -> simplified label -> ontology path."""
    text = raw_output.strip().split("\n")[0].strip()

    # Direct match (case-sensitive first)
    if text in SIMPLE_TO_LABEL:
        return SIMPLE_TO_LABEL[text]

    # Case-insensitive match
    lower_map = {k.lower(): k for k in SIMPLE_TO_LABEL}
    text_lower = text.lower().strip("\"'.,;:!? ")
    if text_lower in lower_map:
        return SIMPLE_TO_LABEL[lower_map[text_lower]]

    # Fuzzy match on the core verb phrase (strip "A " prefix and " B" suffix)
    def get_core(s):
        s = s.lower()
        if s.startswith("a "):
            s = s[2:]
        if s.endswith(" b"):
            s = s[:-2]
        return s.strip()

    text_core = get_core(text_lower)
    best_score, best_label = 0, None
    for simple_label in SIMPLE_LABELS:
        label_core = get_core(simple_label)
        score = SequenceMatcher(None, text_core, label_core).ratio()
        if score > best_score:
            best_score = score
            best_label = simple_label

    if best_score > 0.6 and best_label:
        return SIMPLE_TO_LABEL[best_label]

    # Try matching against ontology paths directly
    all_ontology = list(LABEL_TO_SIMPLE.keys())
    path_lower_map = {l.lower(): l for l in all_ontology}
    if text_lower in path_lower_map:
        return path_lower_map[text_lower]

    path_matches = get_close_matches(text_lower, list(path_lower_map.keys()), n=1, cutoff=0.6)
    if path_matches:
        return path_lower_map[path_matches[0]]

    return "NA"


# ─── Load Test Data ───
print(f"Loading test data from {args.test_file}...")
test_data = load_jsonl(args.test_file)[:500]  # Limit to 500 for faster testing
print(f"Test sentences: {len(test_data)}")

# ─── Build All Prompts (Batched Retrieval) ───
print("Building prompts...")

test_sentences = []
test_entries = []
for sent_idx, entry in enumerate(test_data):
    for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
        test_sentences.append(entry["sentText"])
        test_entries.append((sent_idx, mention_idx, entry["sentText"], rm["em1Text"], rm["em2Text"]))

num_lang = min(args.num_demos, len(lang_demos))
num_en = min(args.max_en_demos, args.num_demos - num_lang)
k_faiss = min(num_lang, len(lang_demos)) if lang_demos else 0

# Batch TF-IDF transform + FAISS search
all_indices = None
if vectorizer and lang_index and k_faiss > 0:
    print(f"Batched FAISS search: {len(test_sentences)} queries, k={k_faiss}...")
    all_query_vecs = vectorizer.transform(test_sentences).toarray().astype(np.float32)
    faiss.normalize_L2(all_query_vecs)
    _, all_indices = lang_index.search(all_query_vecs, k_faiss)
    print("Batched FAISS search complete.")

# Build prompts using precomputed indices
k_en = min(num_en, len(golden_en_demos))
all_prompts = []
prompt_map = []

for i, (sent_idx, mention_idx, sent_text, em1, em2) in enumerate(tqdm(test_entries, desc="Building prompts")):
    demos = []

    # English golden demos first
    if k_en > 0:
        demos.extend(random.sample(golden_en_demos, k_en))

    # Target language demos from batched FAISS results (reversed: most similar last)
    if all_indices is not None:
        lang_results = [lang_demos[idx] for idx in all_indices[i] if idx >= 0]
        demos.extend(reversed(lang_results))

    messages = build_prompt(sent_text, em1, em2, demos)
    all_prompts.append(messages)
    prompt_map.append((sent_idx, mention_idx))

print(f"Total prompts: {len(all_prompts)}")


# ─── Inference ───
def run_vllm(all_prompts):
    from vllm import LLM, SamplingParams

    print("Loading model via vLLM...")
    llm = LLM(
        model=MODEL_NAME,
        tensor_parallel_size=args.tensor_parallel,
        dtype="half",
        max_model_len=2048,
        gpu_memory_utilization=0.95,
    )
    tokenizer = llm.get_tokenizer()

    formatted_prompts = []
    for messages in tqdm(all_prompts, desc="Formatting prompts"):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        formatted_prompts.append(text)

    # Constrained decoding: force output to be exactly one of our valid labels
    try:
        from vllm.sampling_params import GuidedDecodingParams
        guided = GuidedDecodingParams(choice=SIMPLE_LABELS)
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=20,
            guided_decoding=guided,
        )
        print("Using constrained decoding (GuidedDecodingParams).")
    except ImportError:
        # Older vLLM versions: fall back to no constraint
        print("WARNING: GuidedDecodingParams not available. Falling back to unconstrained decoding.")
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=20,
            stop=["\n", "<|eot_id|>"],
        )

    print("Running inference...")
    outputs = llm.generate(formatted_prompts, sampling_params)
    print("Inference complete.")

    return [o.outputs[0].text for o in outputs]


def run_hf(all_prompts):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading model via HF Transformers...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    results = []
    for messages in tqdm(all_prompts, desc="Running inference"):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        generated = tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        results.append(generated)

    print("Inference complete.")
    return results


if args.backend == "vllm":
    raw_outputs = run_vllm(all_prompts)
else:
    raw_outputs = run_hf(all_prompts)


# ─── Collect Predictions ───
predictions = {}
for (sent_idx, mention_idx), raw_text in zip(prompt_map, raw_outputs):
    en_label = enforce_label(raw_text)

    if args.lang == "en" or en_label == "NA":
        final_label = en_label
    elif en_label in en_to_lang:
        final_label = en_to_lang[en_label]
    else:
        final_label = "NA"

    if sent_idx not in predictions:
        predictions[sent_idx] = {}
    predictions[sent_idx][mention_idx] = final_label

# ─── Write Output ───
os.makedirs(args.output_dir, exist_ok=True)
output_path = os.path.join(args.output_dir, f"output_{args.lang}.jsonl")

with open(output_path, "w", encoding="utf-8") as f:
    for sent_idx, entry in enumerate(test_data):
        out_entry = {
            "articleId": entry.get("articleId", ""),
            "sentId": entry.get("sentId", ""),
            "sentText": entry["sentText"],
            "relationMentions": [],
        }
        for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
            label = predictions.get(sent_idx, {}).get(mention_idx, "NA")
            out_entry["relationMentions"].append({
                "em1Text": rm["em1Text"],
                "em2Text": rm["em2Text"],
                "label": label,
            })
        f.write(json.dumps(out_entry, ensure_ascii=False) + "\n")

print(f"Output written to {output_path}")