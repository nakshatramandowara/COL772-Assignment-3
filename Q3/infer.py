"""
Task 3: In-Context Learning for Cross-Lingual Relation Extraction
Uses Llama-3.1-8B-Instruct via vLLM or HF Transformers.
Demo selection and prompt logic imported from demos.py.
"""

import os
os.environ["VLLM_ATTENTION_BACKEND"] = "TORCH_SDPA"
import sys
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
    DemoEngine, SIMPLE_LABELS, LANG_MAP_FILES,
    load_label_map, load_jsonl, enforce_label,
)


# ─── Inference ───
def run_vllm(all_prompts, model_name, tensor_parallel):
    from vllm import LLM, SamplingParams

    print("Loading model via vLLM...")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype="half",
        max_model_len=2048,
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
        print("WARNING: GuidedDecodingParams not available. Falling back to unconstrained.")
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=20,
            stop=["\n", "<|eot_id|>"],
        )

    print("Running inference...")
    outputs = llm.generate(formatted_prompts, sampling_params)
    print("Inference complete.")
    return [o.outputs[0].text for o in outputs]


def run_hf(all_prompts, model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading model via HF Transformers...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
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
                **inputs, max_new_tokens=20, do_sample=False,
                temperature=None, top_p=None,
            )
        generated = tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        results.append(generated)

    print("Inference complete.")
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", type=str, choices=["en", "hi", "kn", "or", "tcy"])
    parser.add_argument("--test_file", type=str, default="en_sft_dataset/valid.jsonl")
    parser.add_argument("--output_dir", type=str, default="Q3/outputs")
    parser.add_argument("--data_dir", type=str, default="sft_dataset")
    parser.add_argument("--num_demos", type=int, default=10)
    parser.add_argument("--golden_demos", type=int, default=2)
    parser.add_argument("--tensor_parallel", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--backend", type=str, default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--max_test_samples", type=int, default=200, help="Max number of test samples to process")
    args = parser.parse_args()

    if not os.path.exists(args.test_file):
        raise FileNotFoundError(f"Test file not found: {args.test_file}")

    # ─── Label Maps ───
    if args.lang == "en":
        en_to_lang = {}
    else:
        en_to_lang = load_label_map(os.path.join(args.data_dir, LANG_MAP_FILES[args.lang]))

    # ─── Demo Engine (loads Llama embeddings, builds FAISS) ───
    engine = DemoEngine(
        lang=args.lang,
        data_dir=args.data_dir,
        num_demos=args.num_demos,
        golden_demos=args.golden_demos,
    )

    # ─── Load Test Data ───
    print(f"Loading test data from {args.test_file}...")
    test_data = load_jsonl(args.test_file)[:args.max_test_samples]
    print(f"Test sentences: {len(test_data)}")

    # ─── Build All Prompts ───
    print("Building prompts...")
    all_prompts = []
    prompt_map = []

    for sent_idx, entry in enumerate(test_data):
        for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
            messages = engine.build_prompt(entry["sentText"], rm["em1Text"], rm["em2Text"])
            all_prompts.append(messages)
            prompt_map.append((sent_idx, mention_idx))

    print(f"Total prompts: {len(all_prompts)}")

    # ─── Free embedder + FAISS memory before loading LLM ───
    engine.free_index()
    del engine
    gc.collect()

    # ─── Inference ───
    if args.backend == "vllm":
        raw_outputs = run_vllm(all_prompts, args.model_name, args.tensor_parallel)
    else:
        raw_outputs = run_hf(all_prompts, args.model_name)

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