"""
Demo selection and prompt construction for Task 3.
Uses [SUB]/[OBJ] entity markers in sentence text.
Subject/Object framing for directionality.
Grounded generation: model outputs labels with actual entity names.
"""
# Add to demos.py
COUNTRIES = {
    "Afghanistan", "Albania", "Algeria", "Andorra", "Angola", "Antigua and Barbuda",
    "Argentina", "Armenia", "Australia", "Austria", "Azerbaijan", "Bahamas", "Bahrain",
    "Bangladesh", "Barbados", "Belarus", "Belgium", "Belize", "Benin", "Bhutan",
    "Bolivia", "Bosnia", "Botswana", "Brazil", "Britain", "Brunei", "Bulgaria",
    "Burkina Faso", "Burma", "Burundi", "Cabo Verde", "Cambodia", "Cameroon", "Canada",
    "Central African Republic", "Chad", "Chile", "China", "Colombia", "Comoros",
    "Congo", "Costa Rica", "Côte d'Ivoire", "Croatia", "Cuba", "Cyprus", "Czech Republic",
    "Democratic Republic of the Congo", "Denmark", "Djibouti", "Dominica",
    "Dominican Republic", "Ecuador", "Egypt", "El Salvador", "England", "Equatorial Guinea",
    "Eritrea", "Estonia", "Eswatini", "Ethiopia", "Fiji", "Finland", "France", "Gabon",
    "Gambia", "Georgia", "Germany", "Ghana", "Greece", "Grenada", "Guatemala", "Guinea",
    "Guinea-Bissau", "Guyana", "Haiti", "Honduras", "Hungary", "Iceland", "India",
    "Indonesia", "Iran", "Iraq", "Ireland", "Israel", "Italy", "Jamaica", "Japan",
    "Jordan", "Kazakhstan", "Kenya", "Kiribati", "Kosovo", "Kuwait", "Kyrgyzstan",
    "Laos", "Latvia", "Lebanon", "Lesotho", "Liberia", "Libya", "Liechtenstein",
    "Lithuania", "Luxembourg", "Macedonia", "Madagascar", "Malawi", "Malaysia",
    "Maldives", "Mali", "Malta", "Marshall Islands", "Mauritania", "Mauritius",
    "Mexico", "Micronesia", "Moldova", "Monaco", "Mongolia", "Montenegro", "Morocco",
    "Mozambique", "Myanmar", "Namibia", "Nauru", "Nepal", "Netherlands", "New Zealand",
    "Nicaragua", "Niger", "Nigeria", "North Korea", "Norway", "Oman", "Pakistan",
    "Palau", "Palestine", "Panama", "Papua New Guinea", "Paraguay", "Peru",
    "Philippines", "Poland", "Portugal", "Qatar", "Romania", "Russia", "Rwanda",
    "Saint Kitts and Nevis", "Saint Lucia", "Saint Vincent and the Grenadines",
    "Samoa", "San Marino", "São Tomé and Príncipe", "Saudi Arabia", "Scotland",
    "Senegal", "Serbia", "Seychelles", "Sierra Leone", "Singapore", "Slovakia",
    "Slovenia", "Solomon Islands", "Somalia", "South Africa", "South Korea",
    "South Sudan", "Soviet Union", "Spain", "Sri Lanka", "Sudan", "Suriname",
    "Sweden", "Switzerland", "Syria", "Taiwan", "Tajikistan", "Tanzania", "Thailand",
    "Timor-Leste", "Togo", "Tonga", "Trinidad and Tobago", "Tunisia", "Turkey",
    "Turkmenistan", "Tuvalu", "U.S.", "U.S.A.", "UK", "Ukraine", "United Arab Emirates",
    "United Kingdom", "United States", "Uruguay", "US", "USA", "USSR", "Uzbekistan",
    "Vanuatu", "Vatican City", "Venezuela", "Vietnam", "Wales", "Yemen", "Zambia",
    "Zimbabwe",
}

def postprocess_label(en_label, em1, em2):
    """Fix nation-specific labels when subject/object isn't a country."""
    # nation containing → location containing if subject isn't a country
    if en_label == "/location/country/administrative_divisions" and em1 not in COUNTRIES:
        return "/location/location/contains"
    # nation with capital → location containing if subject isn't a country
    if en_label == "/location/country/capital" and em1 not in COUNTRIES:
        return "/location/location/contains"
    # nationality → place_lived if object isn't a country
    if en_label == "/people/person/nationality" and em2 not in COUNTRIES:
        return "/people/person/place_lived"
    if en_label == "/location/administrative_division/country" and em2 not in COUNTRIES:
        return "/location/neighborhood/neighborhood_of"
    return en_label

import os
import json
import random
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Q1.util import load_jsonl2

# ─── Label Templates (ontology → grounded format string) ───
# {s} = subject entity name, {o} = object entity name
LABEL_TEMPLATES = {
    "/location/location/contains":                        "{s} is a location containing {o}",
    "/people/person/nationality":                         "{s} is a person with nationality {o}",
    "/location/country/capital":                          "{s} is a nation with capital {o}",
    "/people/person/place_lived":                         "{s} is a person who lived in {o}",
    "/location/administrative_division/country":          "{s} is a location contained in country {o}",
    "/location/country/administrative_divisions":         "{s} is a nation containing {o}",
    "/business/person/company":                           "{s} is a person working at {o}",
    "/location/neighborhood/neighborhood_of":             "{s} is a neighborhood in {o}",
    "/people/person/place_of_birth":                      "{s} is a person who was born in {o}",
    "/people/deceased_person/place_of_death":             "{s} is a person who died in {o}",
    "/people/person/children":                            "{s} is a person with child {o}",
    "/business/company/place_founded":                    "{s} is a company founded in {o}",
    "/business/company_shareholder/major_shareholder_of": "{s} is an investor in {o}",
    "/business/company/major_shareholders":               "{s} is a company with investor {o}",
    "/sports/sports_team_location/teams":                 "{s} is a location hosting team {o}",
    "/sports/sports_team/location":                       "{s} is a team playing in {o}",
    "/people/person/religion":                            "{s} is a person with religion {o}",
    "/people/ethnicity/geographic_distribution":          "{s} is an ethnicity found in {o}",
    "/business/company/founders":                         "{s} is a company founded by {o}",
    "/business/company/advisors":                         "{s} is a company with advisor {o}",
    "/business/company/industry":                         "{s} is a company in industry {o}",
    "/people/person/ethnicity":                           "{s} is a person with ethnicity {o}",
    "/people/ethnicity/people":                           "{s} is an ethnicity of person {o}",
    "/people/person/profession":                          "{s} is a person with profession {o}",
    
}

# Generic X/Y versions for the label handbook in system prompt
LABEL_MAP_XY = {k: v.format(s="X", o="Y") for k, v in LABEL_TEMPLATES.items()}
LABEL_MAP_XY_INV = {v: k for k, v in LABEL_MAP_XY.items()}

# ─── Lang map files ───
LANG_MAP_FILES = {
    "hi": "hi_map.json",
    "kn": "kn_map.json",
    "or": "or_map.json",
    "tcy": "tcy_map.json",
}

LANG_TRAIN_FILES = {
    "hi": "hi_train.jsonl",
    "kn": "kn_train.jsonl",
    "or": "or_train.jsonl",
    "tcy": "tcy_train.jsonl",
}

LABEL_DESC_BLOCK = """Location relations:
- "[SUB] is a location containing [OBJ]"
- "[SUB] is a nation with capital [OBJ]" ([SUB] must be a nation)
- "[SUB] is a nation containing [OBJ]" ([SUB] must be a nation)
- "[SUB] is a location contained in country [OBJ]" ([OBJ] must be a country)
- "[SUB] is a neighborhood in [OBJ]"
- "[SUB] is a location hosting team [OBJ]"

People relations:
- "[SUB] is a person with nationality [OBJ]" ([OBJ] MUST be a nation/country)
- "[SUB] is a person who lived in [OBJ]"
- "[SUB] is a person who died in [OBJ]"
- "[SUB] is a person who was born in [OBJ]"
- "[SUB] is a person with child [OBJ]"
- "[SUB] is a person with profession [OBJ]"
- "[SUB] is a person with religion [OBJ]"
- "[SUB] is a person with ethnicity [OBJ]"
- "[SUB] is a person who works for [OBJ]"

Business relations:
- "[SUB] is a company founded by [OBJ]"
- "[SUB] is a company founded in [OBJ]"
- "[SUB] is a company with investor [OBJ]"
- "[SUB] is an investor in [OBJ]"
- "[SUB] is a company with advisor [OBJ]"
- "[SUB] is a company in industry [OBJ]"

Sports relations:
- "[SUB] is a team playing in [OBJ]"

Ethnicity relations:
- "[SUB] is an ethnicity of person [OBJ]"
- "[SUB] is an ethnicity found in [OBJ]"
"""

SYSTEM_PROMPT = f"""You are a highly precise relation extraction system.
Given a sentence with two marked entities — [SUB]...[/SUB] for Subject and [OBJ]...[/OBJ] for Object — output the relation using the actual entity names.

IMPORTANT: The relation is DIRECTIONAL — always from Subject to Object. Pay close attention to the markers.

Below is the relation label handbook with descriptions and examples. Use it to guide your output.:
{LABEL_DESC_BLOCK}
In your output, replace [SUB] with the Subject's name and [OBJ] with the Object's name.
Example: Subject="USA", Object="Texas" → "USA is a location containing Texas"
Example: Subject="Texas", Object="USA" → "Texas is a location contained in country USA"
Example: Subject="France", Object="Paris" → "France is a nation with capital Paris"
Example: Subject="Paris", Object="France" → "Paris is a location contained in country France"
Example: Subject ="Modi", Object = "India" → "Modi is a person with nationality India"
Example: Subject ="Modi", Object = "Gujarat" → "Modi is a person who lived in Gujarat" 

SPECIFICITY: When multiple relations could apply, choose the most specific one.
Example: Subject="China", Object="Beijing" → "China is a nation with capital Beijing" (more specific than "China contains location Beijing")

Output ONLY the relation with actual entity names, nothing else."""

# ─── Golden demos ───
GOLDEN_EN_DEMOS = [
    {
        "sentence": "The devastating earthquake destroyed several villages in Sichuan Province, China, leaving thousands homeless.",
        "em1": "China", "em2": "Sichuan Province",
        "label": "/location/country/administrative_divisions",
    },
    {
        "sentence": "Paris has long been considered the cultural heart of France.",
        "em1": "Paris", "em2": "France",
        "label": "/location/administrative_division/country",
    },
    {
        "sentence": "The agricultural subsidies were criticized across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria", "em2": "Germany",
        "label": "/location/administrative_division/country",
    },
    {
        "sentence": "The tech boom has transformed Austin, one of the fastest-growing cities in Texas.",
        "em1": "Texas", "em2": "Austin",
        "label": "/location/location/contains",
    },
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats announced a trade agreement.",
        "em1": "Japan", "em2": "Tokyo",
        "label": "/location/country/capital",
    },
    {
        "sentence": "It was also fictionalized in one of the longest novels ever written, Sironia, Texas by Madison Cooper.",
        "em1": "Madison Cooper", "em2": "Texas",
        "label": "/people/person/place_lived",
    },
    {
        "sentence": "The retrospective features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera", "em2": "Mexico",
        "label": "/people/person/nationality",
    },
    {
        "sentence": "The sweeping regulations were criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during an interview.",
        "em1": "Jamie Dimon", "em2": "JPMorgan Chase",
        "label": "/business/person/company",
    },
    {
        "sentence": "Steve Jobs, who was born in San Francisco, co-founded Apple in his garage.",
        "em1": "Steve Jobs", "em2": "San Francisco",
        "label": "/people/person/place_of_birth",
    },
    {
        "sentence": "The Nobel laureate Alexander Solzhenitsyn died in Moscow at the age of 89.",
        "em1": "Alexander Solzhenitsyn", "em2": "Moscow",
        "label": "/people/deceased_person/place_of_death",
    },
    {
        "sentence": "Larry Page and Sergey Brin founded Google while they were Ph.D. students at Stanford.",
        "em1": "Google", "em2": "Larry Page",
        "label": "/business/company/founders",
    },
    {
        "sentence": "Williamsburg, once a quiet Brooklyn neighborhood, has become a hotspot for young professionals.",
        "em1": "Williamsburg", "em2": "Brooklyn",
        "label": "/location/neighborhood/neighborhood_of",
    },
]


# ─── Utilities ───
def load_jsonl(path):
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
    return results


def _mark_sentence(sentence, em1, em2):
    """Insert [SUB]/[OBJ] markers around entity mentions in the sentence.
    Handles overlapping entities (one contains the other) by marking the longer one first.
    """
    marked = sentence
    # If one entity is a substring of the other, mark the longer one first
    if em1 in em2:
        marked = marked.replace(em2, f"[OBJ]{em2}[/OBJ]", 1)
        # Now mark em1 only outside the already-marked span
        # em1 is inside em2 which is already marked, so find a separate occurrence
        parts = marked.split(f"[OBJ]{em2}[/OBJ]", 1)
        if em1 in parts[0]:
            parts[0] = parts[0].replace(em1, f"[SUB]{em1}[/SUB]", 1)
            marked = f"[OBJ]{em2}[/OBJ]".join(parts)
        elif len(parts) > 1 and em1 in parts[1]:
            parts[1] = parts[1].replace(em1, f"[SUB]{em1}[/SUB]", 1)
            marked = f"[OBJ]{em2}[/OBJ]".join(parts)
        else:
            # em1 only appears inside em2; just mark it there won't work cleanly
            # Fall back: no em1 marker outside em2
            pass
    elif em2 in em1:
        marked = marked.replace(em1, f"[SUB]{em1}[/SUB]", 1)
        parts = marked.split(f"[SUB]{em1}[/SUB]", 1)
        if em2 in parts[0]:
            parts[0] = parts[0].replace(em2, f"[OBJ]{em2}[/OBJ]", 1)
            marked = f"[SUB]{em1}[/SUB]".join(parts)
        elif len(parts) > 1 and em2 in parts[1]:
            parts[1] = parts[1].replace(em2, f"[OBJ]{em2}[/OBJ]", 1)
            marked = f"[SUB]{em1}[/SUB]".join(parts)
    else:
        # No overlap — order doesn't matter
        marked = marked.replace(em1, f"[SUB]{em1}[/SUB]", 1)
        marked = marked.replace(em2, f"[OBJ]{em2}[/OBJ]", 1)
    return marked


def _format_query(sentence, em1, em2):
    marked = _mark_sentence(sentence, em1, em2)
    return f'Sentence: {marked}\nSubject: "{em1}" → Object: "{em2}"'


def _format_answer(ontology_label, em1, em2):
    """Grounded answer: actual entity names in the label."""
    template = LABEL_TEMPLATES.get(ontology_label)
    if template:
        return template.format(s=em1, o=em2)
    # Fallback for unknown labels
    return f"{em1} NA {em2}"


def enforce_label(raw_text, em1, em2):
    """Match grounded output back to ontology label by trying each template."""
    text = raw_text.strip().strip('"').strip("'").strip()

    # Try exact match against expanded templates
    for ont_label, template in LABEL_TEMPLATES.items():
        expected = template.format(s=em1, o=em2)
        if text == expected:
            return ont_label

    # Case-insensitive match
    text_lower = text.lower()
    for ont_label, template in LABEL_TEMPLATES.items():
        expected = template.format(s=em1, o=em2).lower()
        if text_lower == expected:
            return ont_label

    # Try matching against generic (Subject/Object) labels
    if text in LABEL_MAP_INV:
        return LABEL_MAP_INV[text]

    # Strip entity names and try to match the relation pattern
    # Replace actual entity names with Subject/Object and try matching
    text_generic = text.replace(em1, "Subject").replace(em2, "Object")
    if text_generic in LABEL_MAP_INV:
        return LABEL_MAP_INV[text_generic]

    # Substring match as last resort
    for generic_label, ont_label in LABEL_MAP_INV.items():
        if generic_label.lower() in text_lower:
            return ont_label

    return "NA"
def load_label_map(path):
    """Returns {english_ontology_label: lang_label}"""
    raw = json.load(open(path, encoding="utf-8"))
    first_key = next(iter(raw))
    if first_key.startswith("/"):
        return raw
    return {v: k for k, v in raw.items()}


def get_guided_choices(em1, em2):
    """Generate the list of valid grounded labels for constrained decoding."""
    return [t.format(s=em1, o=em2) for t in LABEL_TEMPLATES.values()]


def _flatten_demos(data, label_map=None):
    demos = []
    seen = set()
    for entry in data:
        sent = entry["sentText"]
        for rm in entry.get("relationMentions", []):
            key = (rm["em1Text"], rm["em2Text"])
            if key in seen:
                continue
            seen.add(key)
            raw_label = rm.get("label", "NA")
            if label_map and raw_label in label_map:
                en_label = label_map[raw_label]
            else:
                en_label = raw_label
            demos.append({
                "sentence": sent,
                "em1": rm["em1Text"],
                "em2": rm["em2Text"],
                "en_label": en_label,
            })
    return demos


# ─── Demo Engine ───
class DemoEngine:
    def __init__(self, lang, data_dir, num_demos=10, golden_demos=2, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        self.lang = lang
        self.num_demos = num_demos
        self.golden_demos = golden_demos

        self.demos = []

        # Lang-specific demos
        if lang in LANG_TRAIN_FILES:
            lang_path = os.path.join(data_dir, LANG_TRAIN_FILES[lang])
            if os.path.exists(lang_path):
                if lang == "en":
                    lang_data = load_jsonl(lang_path)
                else:
                    lang_data = load_jsonl2(lang_path)

                lmap = None
                if lang in LANG_MAP_FILES:
                    map_path = os.path.join(data_dir, LANG_MAP_FILES[lang])
                    lmap = load_label_map(map_path)
                self.demos.extend(_flatten_demos(lang_data, label_map=lmap))

        # English fill
        en_path = os.path.join(data_dir, "en_sft_dataset", "train.jsonl")
        en_data = load_jsonl(en_path)
        self.demos.extend(_flatten_demos(en_data)[:5000])

        print(f"Demo pool: {len(self.demos)} + {len(GOLDEN_EN_DEMOS)} golden (k={num_demos}, golden={golden_demos})")

        # TF-IDF index on raw sentences (no markers — keeps index clean)
        self.sentences = [
            f"{d['em1']} {d['em2']} {d['em1']} {d['em2']} {d['sentence']}"
            for d in self.demos
]
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=50000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.sentences)

    def retrieve(self, query_sent, em1, em2, k=10, max_per_label=1):
        query=f"{em1} {em2} {em1} {em2} {query_sent}"
        q_vec = self.vectorizer.transform([query])
        scores = (self.tfidf_matrix @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(scores)[::-1]

        selected = []
        label_counts = {}
        for i in top_idx:
            if len(selected) >= k:
                break
            label = self.demos[i]["en_label"]
            label_counts[label] = label_counts.get(label, 0) + 1
            if label_counts[label] > max_per_label:
                continue
            selected.append(self.demos[i])
        return selected[::-1]  # reverse to put best demos at end for better in-context learning

    def build_prompt(self, sentence, em1, em2):
        retrieved = self.retrieve(sentence,em1,em2,k=self.num_demos - self.golden_demos)
        golden = random.sample(GOLDEN_EN_DEMOS, min(self.golden_demos, len(GOLDEN_EN_DEMOS)))
        all_demos = golden + retrieved#add best demos at end for better in-context learning

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for d in all_demos:
            en_label = d.get("en_label", d.get("label"))
            if en_label not in LABEL_TEMPLATES:
                continue  # skip demos with unknown labels
            messages.append({
                "role": "user",
                "content": _format_query(d["sentence"], d["em1"], d["em2"])
            })
            messages.append({
                "role": "assistant",
                "content": _format_answer(en_label, d["em1"], d["em2"])
            })

        messages.append({"role": "user", "content": _format_query(sentence, em1, em2)})
        return messages

    def free_index(self):
        del self.tfidf_matrix
        del self.vectorizer
        del self.sentences