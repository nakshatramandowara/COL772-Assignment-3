import sys
import json
import re
from sklearn.metrics import f1_score

def normalize_entities(data):
    if "entities" in data:
        return data["entities"]
    elif "relationMentions" in data:
        return [
            {
                "em1": r.get("em1Text", ""), 
                "em2": r.get("em2Text", ""), 
                "relation": r.get("label", "")
            } 
            for r in data["relationMentions"]
        ]
    return []

def evaluate_files(pred_file, ref_file, n_print=15):
    all_true = []
    all_pred = []
    printed = 0

    try:
        with open(pred_file, 'r', encoding='utf-8') as f_pred, \
             open(ref_file, 'r', encoding='utf-8') as f_ref:
            
            for line_idx, (pred_line, ref_line) in enumerate(zip(f_pred, f_ref), 1):
                pred_line = pred_line.strip()
                ref_line = ref_line.strip()
                
                if not ref_line:
                    continue

                # --- 1. Parse Reference ---
                try:
                    ref_data = json.loads(ref_line)
                    true_rels = normalize_entities(ref_data)
                    sent_text = ref_data.get("sentText", "")
                except json.JSONDecodeError:
                    print(f"Warning: Could not parse JSON in reference file at line {line_idx}")
                    true_rels = []
                    sent_text = ""

                # --- 2. Parse Predictions ---
                predicted_rels = []
                if pred_line:
                    try:
                        pred_data = json.loads(pred_line)
                        predicted_rels = normalize_entities(pred_data)
                    except json.JSONDecodeError:
                        match = re.search(r'\{.*\}', pred_line.replace('\n', ''))
                        if match:
                            try:
                                pred_data = json.loads(match.group(0))
                                predicted_rels = normalize_entities(pred_data)
                            except json.JSONDecodeError:
                                pass

                # --- 3. Align and Score ---
                pred_dict = {
                    (p.get('em1', ''), p.get('em2', '')): p.get('relation', '') 
                    for p in predicted_rels
                }

                # Print header for this sentence if we're still in print range
                if printed < n_print and true_rels:
                    print(f"\n{'='*80}")
                    print(f"Line {line_idx} | Sentence: {sent_text[:120]}{'...' if len(sent_text) > 120 else ''}")
                    print(f"{'='*80}")
                    print(f"  {'EM1':<25} {'EM2':<25} {'TRUE LABEL':<40} {'PRED LABEL':<40} MATCH?")
                    print(f"  {'-'*25} {'-'*25} {'-'*40} {'-'*40} ------")

                for t in true_rels:
                    em1 = t.get('em1', '')
                    em2 = t.get('em2', '')
                    true_rel = t.get('relation', '')
                    
                    all_true.append(true_rel)
                    
                    if (em1, em2) in pred_dict:
                        pred_rel = pred_dict[(em1, em2)]
                        all_pred.append(pred_rel)
                    else:
                        pred_rel = "None"
                        all_pred.append("None")

                    if printed < n_print:
                        match_str = "✓" if pred_rel == true_rel else "✗"
                        print(f"  {em1:<25} {em2:<25} {true_rel:<40} {pred_rel:<40} {match_str}")

                if printed < n_print and true_rels:
                    printed += 1

    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # --- 4. Calculate F1 Scores ---
    labels = list(set(all_true + all_pred))
    if "None" in labels: 
        labels.remove("None")

    if not labels:
        print("No valid relations found to evaluate.")
        sys.exit(0)

    macro_f1 = f1_score(all_true, all_pred, labels=labels, average='macro', zero_division=0)
    micro_f1 = f1_score(all_true, all_pred, labels=labels, average='micro', zero_division=0)

    print(f"\n{'='*80}")
    print(f"Evaluation Results:")
    print(f"-------------------")
    print(f"Total True Relations: {len(all_true)}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")

if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print("Usage: python eval.py <predictions_jsonl> <reference_jsonl> [n_print]")
        sys.exit(1)

    predictions_path = sys.argv[1]
    reference_path = sys.argv[2]
    n_print = int(sys.argv[3]) if len(sys.argv) == 4 else 15
    
    evaluate_files(predictions_path, reference_path, n_print)