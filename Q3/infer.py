"""
Task 3: In-Context Learning for Cross-Lingual Relation Extraction
Uses Llama-3.1-8B-Instruct via vLLM with FAISS-based example retrieval for target language,
and a curated "Golden Set" for English fallback examples.
Simplified labels for more reliable generation.
"""

import json
import argparse
import os
import random
import numpy as np
import faiss
from difflib import get_close_matches
from vllm import LLM, SamplingParams
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

random.seed(42)

# ─── Config ───


# Simplified label mapping: ontology path <-> short keyword
LABEL_TO_SIMPLE = {
    "NA":                                                "none",
    "/location/location/contains":                       "contains",
    "/people/person/nationality":                        "nationality",
    "/location/country/capital":                         "capital",
    "/people/person/place_lived":                        "residence",
    "/location/administrative_division/country":         "division_of",
    "/location/country/administrative_divisions":        "has_divisions",
    "/business/person/company":                          "employer",
    "/location/neighborhood/neighborhood_of":            "neighborhood",
    "/people/person/place_of_birth":                     "birthplace",
    "/people/deceased_person/place_of_death":            "deathplace",
    "/business/company/founders":                        "founders",
    "/people/person/children":                           "children",
    "/business/company/place_founded":                   "founded_in",
    "/business/company_shareholder/major_shareholder_of":"has_shareholders",
    "/business/company/major_shareholders":              "invests_in",
    "/sports/sports_team_location/teams":                "hosts_teams",
    "/sports/sports_team/location":                      "team_based_in",
    "/people/person/religion":                           "religion",
    "/people/ethnicity/geographic_distribution":         "ethnic_region",
    "/business/company/advisors":                        "advisors",
    "/people/person/ethnicity":                          "ethnicity",
    "/people/ethnicity/people":                          "ethnic_people",
    "/people/person/profession":                         "profession",
    "/business/company/industry":                        "industry",
}
SIMPLE_TO_LABEL = {v: k for k, v in LABEL_TO_SIMPLE.items()}
SIMPLE_LABELS = list(SIMPLE_TO_LABEL.keys())

parser = argparse.ArgumentParser()
parser.add_argument("lang", type=str, choices=["en","hi", "kn", "or", "tcy"])
parser.add_argument("--test_file", type=str,default="en_sft_dataset/valid.jsonl")
parser.add_argument("--output_dir", type=str,default="Q3/outputs")
parser.add_argument("--data_dir", type=str, default="sft_dataset")
parser.add_argument("--num_demos", type=int, default=10)
parser.add_argument("--max_en_demos", type=int, default=4)
parser.add_argument("--tensor_parallel", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")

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
        "label": "contains",
    },
    {
        "sentence": "The retrospective at the Museum of Modern Art prominently features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera",
        "em2": "Mexico",
        "label": "nationality",
    },
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats emerged early Tuesday morning to announce a tentative bilateral trade agreement.",
        "em1": "Japan",
        "em2": "Tokyo",
        "label": "capital",
    },
    {
        "sentence": "Before ascending to the presidency, Barack Obama spent his formative years working as a community organizer on the South Side of Chicago.",
        "em1": "Barack Obama",
        "em2": "Chicago",
        "label": "residence",
    },
    {
        "sentence": "The agricultural subsidies proposed by the European Union sparked fierce protests across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria",
        "em2": "Germany",
        "label": "division_country",
    },
    {
        "sentence": "The sweeping financial regulations were heavily criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during a television interview.",
        "em1": "Jamie Dimon",
        "em2": "JPMorgan Chase",
        "label": "employer",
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
    en_to_lang = {}  # identity — no mapping needed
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
            # Map Indic label -> English ontology label
            if label_map:
                label = label_map.get(label, label)
            # Convert ontology label -> simplified keyword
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
# Sample down English demos for FAISS — 94k is overkill

if args.lang == "en":
    lang_data = load_jsonl(os.path.join("en_sft_dataset", "train.jsonl"))
    lang_demos = flatten_to_pairs(lang_data)  # no label_map needed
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


# ─── Retrieve Demos ───
def retrieve_demos(query_sentence, num_lang, num_en):
    """
    Returns demos ordered: English golden first, then target language.
    Most similar target-language example is last (closest to test query in prompt).
    """
    demos = []

    # 1. English golden demos first (anchors task format)
    if num_en > 0:
        k_en = min(num_en, len(golden_en_demos))
        demos.extend(random.sample(golden_en_demos, k_en))

    # 2. Target language demos last via FAISS (most influence)
    if lang_index and vectorizer and num_lang > 0:
        query_vec = vectorizer.transform([query_sentence]).toarray().astype(np.float32)
        faiss.normalize_L2(query_vec)

        k = min(num_lang, len(lang_demos))
        scores, indices = lang_index.search(query_vec, k)

        # Reverse: least similar first, most similar last (closest to query)
        lang_results = []
        for i in indices[0]:
            if i >= 0:
                lang_results.append(lang_demos[i])
        demos.extend(reversed(lang_results))

    return demos


# ─── Prompt Construction ───
SYSTEM_PROMPT = f"""You are a relation extraction system. Given a sentence and two entities, predict the relationship between them using a single keyword.

Valid keywords:
{', '.join(SIMPLE_LABELS)}

Rules:
- Output ONLY one keyword from the list above.
- If no relation exists, output: none
- Do not explain or add any other text."""


def build_prompt(test_sentence, em1, em2, demos):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for demo in demos:
        user_msg = f'Sentence: "{demo["sentence"]}"\nEntity 1: {demo["em1"]}\nEntity 2: {demo["em2"]}'
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": demo["label"]})

    test_msg = f'Sentence: "{test_sentence}"\nEntity 1: {em1}\nEntity 2: {em2}'
    messages.append({"role": "user", "content": test_msg})

    return messages


# ─── Post-Processing ───
def enforce_label(raw_output):
    """Map raw model output -> simplified label -> ontology path."""
    text = raw_output.strip().split("\n")[0].strip().lower()
    text = text.strip("\"'.,;:!? ")

    # Exact match against simplified labels
    if text in SIMPLE_TO_LABEL:
        return SIMPLE_TO_LABEL[text]

    # Fuzzy match against simplified labels
    matches = get_close_matches(text, SIMPLE_LABELS, n=1, cutoff=0.6)
    if matches:
        return SIMPLE_TO_LABEL[matches[0]]

    # Fallback: check if model output a full ontology path
    all_ontology = list(LABEL_TO_SIMPLE.keys())
    lower_map = {l.lower(): l for l in all_ontology}
    if text in lower_map:
        return lower_map[text]

    path_matches = get_close_matches(text, list(lower_map.keys()), n=1, cutoff=0.6)
    if path_matches:
        return lower_map[path_matches[0]]

    return "NA"


# ─── Load Test Data ───
print(f"Loading test data from {args.test_file}...")
test_data = load_jsonl(args.test_file)
print(f"Test sentences: {len(test_data)}")

# ─── Build All Prompts (Batched Retrieval) ───
print("Building prompts...")
all_prompts = []
prompt_map = []  # (sentence_idx, mention_idx)

# Collect all test queries first
test_sentences = []
test_entries = []  # (sent_idx, mention_idx, sentText, em1, em2)
for sent_idx, entry in enumerate(tqdm(test_data, desc="Collecting queries")):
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

# ─── vLLM Inference ───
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

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=10,
    stop=["\n", "<|eot_id|>"],
)

print("Running inference...")
outputs = llm.generate(formatted_prompts, sampling_params)
print("Inference complete.")

# ─── Collect Predictions ───
predictions = {}
for (sent_idx, mention_idx), output in tqdm(zip(prompt_map, outputs), total=len(prompt_map), desc="Collecting predictions"):
    raw_text = output.outputs[0].text
    en_label = enforce_label(raw_text)

    if args.lang == "en" or en_label == "NA":
        final_label = en_label  # already in English ontology form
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
    for sent_idx, entry in enumerate(tqdm(test_data, desc="Writing output")):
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