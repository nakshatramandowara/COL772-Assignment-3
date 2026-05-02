from common import load_jsonl2, load_label_map
import os
# os.environ["VLLM_ATTENTION_BACKEND"] = "TORCH_SDPA"
os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
# import sys
from vllm import LLM, SamplingParams
from vllm.model_executor.guided_decoding import GuidedDecodingRequest
# sys.modules["flashinfer"] = None
# sys.modules["flashinfer.decode"] = None
# sys.modules["flashinfer.prefill"] = None
# sys.modules["flashinfer.jit"] = None
# sys.modules["flashinfer.jit.core"] = None
# sys.modules["flashinfer.jit.cpp_ext"] = None

import json
import argparse
import gc
import re
from tqdm import tqdm
from common import load_jsonl2,load_label_map
from demos import (
    DemoEngine, LABEL_TEMPLATES,SUFFIX_TO_LABEL, get_guided_choices,postprocess_label
)

def run_vllm(all_prompts, model_name, tensor_parallel=1):
    print("Loading model via vLLM...")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype="half",
        max_model_len=8000,
        enforce_eager=False,guided_decoding_backend="lm-format-enforcer"
    )

    tokenizer = llm.get_tokenizer()
    kn = "ದಕ್ಷಿಣ ಕೊರಿಯಾದ ರಾಜಧಾನಿ ಸಿಯೋಲ್ ಆಗಿದೆ"
    or_ = "ଦକ୍ଷିଣ କୋରିଆର ରାଜଧାନୀ ସିଓଲ ଅଟେ"
    print("lengths- ",len(tokenizer.encode(kn)), len(tokenizer.encode(or_)))
    formatted_prompts = []
    for messages in tqdm(all_prompts, desc="Formatting prompts"):
        # Pop the partial assistant message before templating
        partial = messages.pop()  # {"role": "assistant", "content": em1}
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        # Manually append the partial assistant prefix
        text += partial["content"]
        formatted_prompts.append(text)
    
    #  sampling params with GuidedDecodingParams
    params=SamplingParams(temperature=0.0,
            max_tokens=50,
            stop=["\n", "<|eot_id|>"],)
    choices=get_guided_choices()
    print("Running inference...")
    outputs = llm.generate(formatted_prompts, sampling_params=params,
                           guided_options_request={"guided_choice":choices})
    print("Inference complete.")
    return [o.outputs[0].text for o in outputs]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", type=str, choices=["en", "hi", "kn", "or", "tcy"])
    parser.add_argument("--test_file", type=str, default="../en_sft_dataset/valid.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--data_dir", type=str, default="../sft_dataset")
    parser.add_argument("--num_demos", type=int, default=9)
    parser.add_argument("--golden_demos", type=int, default=4)
    parser.add_argument("--tensor_parallel", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--max_test_samples", type=int, default=-1)
    args = parser.parse_args()

    if not os.path.exists(args.test_file):
        raise FileNotFoundError(f"Test file not found: {args.test_file}")

    
    # Build demo engine
    engine = DemoEngine(
        lang=args.lang,
        data_dir=args.data_dir,
        num_demos=args.num_demos,
        golden_demos=args.golden_demos,
    )

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    if args.lang == "en" and args.max_test_samples!=-1:
        test_data = load_jsonl2(args.test_file)[:args.max_test_samples]
    else:
        test_data = load_jsonl2(args.test_file)
    print(f"Test sentences: {len(test_data)}")

    # Build prompts, choices, and reverse maps
    print("Building prompts...")
    all_prompts = []
   
    prompt_map = []
    
    for sent_idx, entry in enumerate(test_data):
        for mention_idx, rm in enumerate(entry.get("relationMentions", [])):
            em1, em2 = rm["em1Text"].strip(), rm["em2Text"].strip()
            messages = engine.build_prompt(entry["sentText"], em1, em2)
            all_prompts.append(messages)
            prompt_map.append((sent_idx, mention_idx, em1, em2))
    print(f"Total prompts: {len(all_prompts)}")

    # Free retrieval memory
    engine.free_index()
    del engine
    gc.collect()

    # Inference
    raw_outputs = run_vllm(all_prompts,args.model_name, args.tensor_parallel)

    # Map predictions — direct lookup, no fuzzy matching needed
    predictions = {}
    # Label map: english ontology → target lang label
    en_to_lang = load_label_map(args.lang,invert=False)

    for (sent_idx, mention_idx, em1, em2), raw_text in zip(prompt_map, raw_outputs):
        
        en_label = SUFFIX_TO_LABEL.get(raw_text, "NA")
        if en_label == "NA":
            print(f"MISS sent={sent_idx} mention={mention_idx}")
            print(f"  raw_text={repr(raw_text)}")
            print(f"  em1={repr(em1)} em2={repr(em2)}")

        # nation-specific logic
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
