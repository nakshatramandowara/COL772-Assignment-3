import sys
import json
import re
from collections import defaultdict
from sklearn.metrics import f1_score, classification_report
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
def load_label_map(path):
    with open(path) as f:
        return json.load(f)
def evaluate_files(pred_file, ref_file, n_print=8, n_worst_examples=10, target_classes=None):
    all_true = []
    all_pred = []
    # Track full context for each (true, pred) pair so we can show
    # examples for the worst-performing classes later.
    all_records = []  # each: {em1, em2, true, pred, sent, line}
    printed = 0

    try:
        pred_entries = load_jsonl2(pred_file)
        ref_entries = load_jsonl2(ref_file)[args.start:]

        for line_idx, (pred_data, ref_data) in enumerate(zip(pred_entries, ref_entries), 1):
            true_rels = normalize_entities(ref_data)
            sent_text = ref_data.get("sentText", "")
            predicted_rels = normalize_entities(pred_data)
            # if not ref_line:
            #     continue

            # # --- 1. Parse Reference ---
            # try:
            #     ref_data = json.loads(ref_line)
            #     true_rels = normalize_entities(ref_data)
            #     sent_text = ref_data.get("sentText", "")
            # except json.JSONDecodeError:
            #     print(f"Warning: Could not parse JSON in reference file at line {line_idx}")
            #     true_rels = []
            #     sent_text = ""

            # # --- 2. Parse Predictions ---
            # predicted_rels = []
            # if pred_line:
            #     try:
            #         pred_data = json.loads(pred_line)
            #         predicted_rels = normalize_entities(pred_data)
            #     except json.JSONDecodeError:
            #         match = re.search(r'\{.*\}', pred_line.replace('\n', ''))
            #         if match:
            #             try:
            #                 pred_data = json.loads(match.group(0))
            #                 predicted_rels = normalize_entities(pred_data)
            #             except json.JSONDecodeError:
            #                 pass

            # --- 3. Align and Score ---
            pred_dict = {
                (p.get('em1', ''), p.get('em2', '')): p.get('relation', '') 
                for p in predicted_rels
            }

            # Print header for this sentence if we're still in print range
            if printed < n_print and true_rels:
                print(f"\n{'='*80}")
                print(f"Line {line_idx} | Sentence: {sent_text}")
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

                all_records.append({
                    "em1": em1,
                    "em2": em2,
                    "true": true_rel,
                    "pred": pred_rel,
                    "sent": sent_text,
                    "line": line_idx,
                })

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

    # --- 5. Classification Report ---
    # Include "None" in the report so we can see how often the model
    # simply fails to predict a relation for a given entity pair.
    report_labels = sorted(set(all_true + all_pred))
    print(f"\n{'='*80}")
    print("Classification Report (per class):")
    print(f"{'='*80}")
    print(classification_report(
        all_true,
        all_pred,
        labels=report_labels,
        digits=4,
        zero_division=0,
    ))

    # --- 6. Per-class analysis for user-specified classes ---
    report_dict = classification_report(
        all_true,
        all_pred,
        labels=report_labels,
        output_dict=True,
        zero_division=0,
    )

    if not target_classes:
        print("\nNo target classes specified; skipping per-class analysis.")
        return

    selected = []
    for cls in target_classes:
        if cls not in report_dict:
            print(f"\nWarning: class '{cls}' not found in data. Skipping.")
            continue
        stats = report_dict[cls]
        selected.append((
            cls,
            stats["f1-score"],
            stats["precision"],
            stats["recall"],
            stats["support"],
        ))

    if not selected:
        print("\nNo valid target classes to analyze.")
        return

    print(f"\n{'='*80}")
    print("Selected classes:")
    print(f"{'='*80}")
    for cls, f1, p, r, sup in selected:
        print(f"  {cls:<40} f1={f1:.4f}  precision={p:.4f}  recall={r:.4f}  support={int(sup)}")

    # Group records by true and by predicted class so we can see both
    # false negatives (truth was cls, model said something else) and
    # false positives (model said cls, truth was something else).
    records_by_true = defaultdict(list)
    records_by_pred = defaultdict(list)
    for rec in all_records:
        records_by_true[rec["true"]].append(rec)
        records_by_pred[rec["pred"]].append(rec)

    for cls, f1, p, r, sup in selected:
        print(f"\n{'#'*80}")
        print(f"# Class: {cls}   (f1={f1:.4f}, support={int(sup)})")
        print(f"{'#'*80}")

        # ---- View 1: truth == cls ----
        true_recs = records_by_true.get(cls, [])

        confusion_fn = defaultdict(int)
        for rec in true_recs:
            confusion_fn[rec["pred"]] += 1
        print("\nConfusion (true=%s -> pred):" % cls)
        for pred_label, count in sorted(confusion_fn.items(), key=lambda x: -x[1]):
            marker = "  (correct)" if pred_label == cls else ""
            print(f"  {pred_label:<40} {count}{marker}")

        mistakes = [rec for rec in true_recs if rec["pred"] != cls]
        correct = [rec for rec in true_recs if rec["pred"] == cls]
        fn_examples = (mistakes + correct)[:n_worst_examples]

        print(f"\nExamples where true={cls} (showing up to {n_worst_examples}, mistakes first):")
        for i, rec in enumerate(fn_examples, 1):
            status = "WRONG" if rec["pred"] != cls else "OK"
            print(f"\n  [{i}] line {rec['line']}  [{status}]")
            print(f"      sent : {rec['sent']}")
            print(f"      em1  : {rec['em1']}")
            print(f"      em2  : {rec['em2']}")
            print(f"      true : {rec['true']}")
            print(f"      pred : {rec['pred']}")

        # ---- View 2: pred == cls ----
        pred_recs = records_by_pred.get(cls, [])

        confusion_fp = defaultdict(int)
        for rec in pred_recs:
            confusion_fp[rec["true"]] += 1
        print("\nConfusion (pred=%s <- true):" % cls)
        for true_label, count in sorted(confusion_fp.items(), key=lambda x: -x[1]):
            marker = "  (correct)" if true_label == cls else ""
            print(f"  {true_label:<40} {count}{marker}")

        false_positives = [rec for rec in pred_recs if rec["true"] != cls]
        fp_examples = false_positives[:n_worst_examples]

        print(f"\nFalse positives (pred={cls}, true!={cls}); showing up to {n_worst_examples}:")
        for i, rec in enumerate(fp_examples, 1):
            print(f"\n  [{i}] line {rec['line']}")
            print(f"      sent : {rec['sent']}")
            print(f"      em1  : {rec['em1']}")
            print(f"      em2  : {rec['em2']}")
            print(f"      true : {rec['true']}")
            print(f"      pred : {rec['pred']}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate relation-extraction predictions against a reference file."
    )
    parser.add_argument("predictions", help="Path to predictions JSONL file")
    parser.add_argument("reference", help="Path to reference JSONL file")
    parser.add_argument("--n-print", type=int, default=15,
                        help="Number of sentences to print in detail (default: 15)")
    parser.add_argument("--n-worst-examples", type=int, default=10,
                        help="Number of examples to show per selected class (default: 10)")
    parser.add_argument("--class", dest="classes", action="append", default=None,
                        help="Full label of a class to analyze. Repeat for multiple classes.")
    parser.add_argument("--start", type=int, default=0,)

    args = parser.parse_args()

    evaluate_files(
        args.predictions,
        args.reference,
        args.n_print,
        args.n_worst_examples,
        target_classes=args.classes,
    )