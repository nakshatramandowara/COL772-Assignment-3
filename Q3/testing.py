"""
Quick test: send one example, print full prompt + model output.
Usage: python testing.py
Edit TEST_EXAMPLE below.
"""

from infer import run_vllm
from demos import DemoEngine, enforce_label, LABEL_MAP
import gc

# ─── Edit this ───
TEST_EXAMPLE = {
    "sentence": "It was also fictionalized in one of the longest novels ever written, Sironia, Texas by Madison Cooper.",
    "em1": "Madison Cooper",
    "em2": "Texas",
    "label": "PERSON_LIVED_IN",
}

# ─── Build prompt ───
if __name__ == '__main__':
    engine = DemoEngine(lang="en", data_dir="sft_dataset", num_demos=10, golden_demos=2)
    messages = engine.build_prompt(TEST_EXAMPLE["sentence"], TEST_EXAMPLE["em1"], TEST_EXAMPLE["em2"])

    print("=" * 80)
    print("FULL PROMPT")
    print("=" * 80)
    for msg in messages:
        print(f"\n[{msg['role']}]")
        print(msg["content"])

    print("\n" + "=" * 80)
    print(f"EXPECTED: {TEST_EXAMPLE['label']}")
    print("=" * 80)

    engine.free_index()
    del engine
    gc.collect()

    # ─── Inference ───
    raw_outputs = run_vllm([messages], "meta-llama/Meta-Llama-3.1-8B-Instruct", tensor_parallel=2)
    raw = raw_outputs[0]

    parsed = enforce_label(raw)
    expected = TEST_EXAMPLE.get("label", "")

    print("\n" + "=" * 80)
    print(f"RAW OUTPUT: '{raw}'")
    print(f"PARSED:     {parsed}")
    print(f"EXPECTED:   {expected}")
    print(f"MATCH:      {'✓' if parsed == expected else '✗'}")
    print("=" * 80)