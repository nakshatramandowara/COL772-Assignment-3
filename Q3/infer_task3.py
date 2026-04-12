"""
Task 3: In-Context Learning for Cross-Lingual Relation Extraction
Uses Llama-3.1-8B-Instruct via vLLM.
Constrained decoding via guided_choice — output is guaranteed valid.
"""

import os
os.environ["VLLM_ATTENTION_BACKEND"] = "TORCH_SDPA"
import sys

# Adds the parent directory (A) to the search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Q1.util import load_jsonl2
sys.modules["flashinfer"] = None
sys.modules["flashinfer.decode"] = None
sys.modules["flashinfer.prefill"] = None
sys.modules["flashinfer.jit"] = None
sys.modules["flashinfer.jit.core"] = None
sys.modules["flashinfer.jit.cpp_ext"] = None

import json
import argparse
import gc
from tqdm import tqdm

from demos import (
    DemoEngine, LANG_MAP_FILES, LABEL_TEMPLATES,
    load_label_map, load_jsonl, get_guided_choices,postprocess_label
)


def run_vllm(all_prompts, all_choices, model_name, tensor_parallel):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    print("Loading model via vLLM...")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype="half",
        max_model_len=4096,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()

    formatted_prompts = []
    for messages in tqdm(all_prompts, desc="Formatting prompts"):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        formatted_prompts.append(text)

    # Per-request sampling params with structured_outputs choice
    all_params = []
    for choices in tqdm(all_choices, desc="Building sampling params"):
        all_params.append(SamplingParams(
            temperature=0.0,
            max_tokens=50,
            stop=["\n", "<|eot_id|>"],
            structured_outputs=StructuredOutputsParams(choice=choices),
        ))

    print("Running inference...")
    outputs = llm.generate(formatted_prompts, sampling_params=all_params)
    print("Inference complete.")
    return [o.outputs[0].text for o in outputs]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", type=str, choices=["en", "hi", "kn", "or", "tcy"])
    parser.add_argument("--test_file", type=str, default="sft_dataset/en_sft_dataset/valid.jsonl")
    parser.add_argument("--output_dir", type=str, default="Q3/outputs")
    parser.add_argument("--data_dir", type=str, default="sft_dataset")
    parser.add_argument("--num_demos", type=int, default=11)
    parser.add_argument("--golden_demos", type=int, default=5)
    parser.add_argument("--tensor_parallel", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--max_test_samples", type=int, default=300)
    args = parser.parse_args()

    if not os.path.exists(args.test_file):
        raise FileNotFoundError(f"Test file not found: {args.test_file}")

    # Label map: english ontology → target lang label
    if args.lang == "en":
        en_to_lang = {}
    else:
        en_to_lang = load_label_map(os.path.join(args.data_dir, LANG_MAP_FILES[args.lang]))

    # Build demo engine
    engine = DemoEngine(
        lang=args.lang,
        data_dir=args.data_dir,
        num_demos=args.num_demos,
        golden_demos=args.golden_demos,
    )

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    if args.lang == "en":
        test_data = load_jsonl(args.test_file)[1000:1000+args.max_test_samples]
    else:
        test_data = load_jsonl2(args.test_file)
    print(f"Test sentences: {len(test_data)}")

    # Build prompts, choices, and reverse maps
    print("Building prompts...")
    all_prompts = []
    all_choices = []
    all_choice_maps = []
    prompt_map = []
    for sent_idx, entry in enumerate(test_data):
        for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
            em1, em2 = rm["em1Text"], rm["em2Text"]
            messages = engine.build_prompt(entry["sentText"], em1, em2)
            all_prompts.append(messages)

            choices = get_guided_choices(em1, em2)
            all_choices.append(choices)
            all_choice_maps.append({
                t.format(s=em1, o=em2): k
                for k, t in LABEL_TEMPLATES.items()
            })

            prompt_map.append((sent_idx, mention_idx, em1, em2))
    print(f"Total prompts: {len(all_prompts)}")

    # Free retrieval memory
    engine.free_index()
    del engine
    gc.collect()

    # Inference
    raw_outputs = run_vllm(all_prompts, all_choices, args.model_name, args.tensor_parallel)

    # Map predictions — direct lookup, no fuzzy matching needed
    predictions = {}
    for (sent_idx, mention_idx, em1, em2), raw_text, choice_map in zip(prompt_map, raw_outputs, all_choice_maps):
        en_label = choice_map.get(raw_text.strip(), "NA")
        en_label = postprocess_label(en_label, em1, em2)

        if args.lang == "en" or en_label == "NA":
            final_label = en_label
        elif en_label in en_to_lang:
            final_label = en_to_lang[en_label]
        else:
            final_label = "NA"

        predictions.setdefault(sent_idx, {})[mention_idx] = final_label

    # Write output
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