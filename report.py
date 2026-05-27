"""
Reads judgements.json and produces:
  - report.csv   — one row per question, all models × variants as columns
                   includes answer, gemini verdict, search count per combo
  - report.html  — accuracy summary + variance drill-down + failure drill-down
                   failures include full search chains (query + results)
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

VARIANTS = ["zero_shot", "detailed", "few_shot"]


# ── helpers ───────────────────────────────────────────────────────────────────

def load(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pivot(judgements: list):
    """
    data[question_id][(model, variant)] = {answer, correct, reasoning, search_steps, searches_made}
    meta[question_id] = {question, expected}
    """
    data = defaultdict(dict)
    meta = {}
    for j in judgements:
        key = (j["model"], j["prompt_variant"])
        data[j["question_id"]][key] = {
            "answer": j.get("answer", ""),
            "correct": j.get("correct", False),
            "reasoning": j.get("judge_reasoning", ""),
            "search_steps": j.get("search_steps", []),
            "searches_made": j.get("searches_made", 0),
        }
        meta[j["question_id"]] = {
            "question": j["question"],
            "expected": j["expected"],
        }
    return data, meta


def variance_score(results: dict) -> float:
    """0 = all same outcome, 1 = max disagreement (half right / half wrong)."""
    if not results:
        return 0.0
    correct = sum(1 for v in results.values() if v["correct"])
    p = correct / len(results)
    return 1 - abs(2 * p - 1)


# ── CSV ───────────────────────────────────────────────────────────────────────

def build_csv(data: dict, meta: dict, output_path: str = "report.csv"):
    models = sorted({m for qid in data for (m, _) in data[qid]})
    combos = [(m, v) for m in models for v in VARIANTS]

    fieldnames = ["question_id", "question", "expected"]
    for m, v in combos:
        fieldnames += [
            f"{m}__{v}__answer",
            f"{m}__{v}__correct",
            f"{m}__{v}__searches",
        ]
    fieldnames.append("human_verdict")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qid in sorted(data.keys()):
            m = meta[qid]
            row = {
                "question_id": qid,
                "question": m["question"],
                "expected": m["expected"],
                "human_verdict": "",
            }
            for model, variant in combos:
                vd = data[qid].get((model, variant), {})
                row[f"{model}__{variant}__answer"] = vd.get("answer", "N/A")
                row[f"{model}__{variant}__correct"] = "correct" if vd.get("correct") else "wrong"
                row[f"{model}__{variant}__searches"] = vd.get("searches_made", "N/A")
            writer.writerow(row)

    print(f"CSV saved → {output_path}")


# ── HTML ──────────────────────────────────────────────────────────────────────

def _search_chain_html(search_steps: list) -> str:
    if not search_steps:
        return "<p class='no-search'>No searches recorded.</p>"
    parts = []
    for s in search_steps:
        results_text = s.get("tavily_results", "").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(
            f'<div class="search-step">'
            f'<div class="search-query">🔍 Search {s.get("iteration", "?")}:'
            f' <code>{s.get("tavily_query", "")}</code></div>'
            f'<div class="search-results">{results_text}</div>'
            f'</div>'
        )
    return "".join(parts)


def build_html(data: dict, meta: dict, output_path: str = "report.html"):
    models = sorted({m for qid in data for (m, _) in data[qid]})

    # accuracy table
    accuracy = defaultdict(lambda: {"correct": 0, "total": 0})
    for qid, combos in data.items():
        for (model, variant), vd in combos.items():
            k = (model, variant)
            accuracy[k]["total"] += 1
            if vd["correct"]:
                accuracy[k]["correct"] += 1

    def acc_cell(model, variant):
        a = accuracy.get((model, variant), {"correct": 0, "total": 0})
        c, t = a["correct"], a["total"]
        if t == 0:
            return "<td>—</td>"
        pct = 100 * c / t
        color = "#c6efce" if pct >= 70 else "#ffc7ce" if pct < 50 else "#ffeb9c"
        return f'<td style="background:{color};text-align:center">{c}/{t} ({pct:.0f}%)</td>'

    # variance section — questions sorted by variance score descending
    scored = sorted(data.items(), key=lambda x: variance_score(x[1]), reverse=True)
    high_variance = [(qid, d) for qid, d in scored if variance_score(d) > 0]

    variance_html = ""
    for qid, combos in high_variance:
        m = meta[qid]
        score = variance_score(combos)
        correct_count = sum(1 for v in combos.values() if v["correct"])
        total_count = len(combos)
        variance_html += f"""
        <div class="card">
          <h3>Q{qid} — variance {score:.2f} &nbsp;
            <span class="badge">✓ {correct_count}/{total_count}</span></h3>
          <p><strong>Question:</strong> {m['question']}</p>
          <p><strong>Expected:</strong> <span class="expected">{m['expected']}</span></p>
          <table class="inner">
            <tr><th>Model</th><th>Variant</th><th>Answer</th><th>Correct?</th></tr>
        """
        for (model, variant) in sorted(combos.keys()):
            vd = combos[(model, variant)]
            bg = "#c6efce" if vd["correct"] else "#ffc7ce"
            mark = "✓" if vd["correct"] else "✗"
            variance_html += f"""
            <tr style="background:{bg}">
              <td>{model}</td><td>{variant}</td>
              <td>{vd['answer']}</td>
              <td style="text-align:center">{mark}</td>
            </tr>"""
        variance_html += "</table></div>"

    # failures section — per (question, model, variant) that failed, with full search chain
    # alongside the first successful run on the same question (if any)
    failures_html = ""
    for qid in sorted(data.keys()):
        m = meta[qid]
        # find a successful run for this question to use as reference
        reference = next(
            ((k, v) for k, v in data[qid].items() if v["correct"]),
            None
        )
        for (model, variant) in sorted(data[qid].keys()):
            vd = data[qid][(model, variant)]
            if vd["correct"]:
                continue

            if reference and reference[0] != (model, variant):
                ref_key, ref_vd = reference
                ref_html = f"""
                <div class="ref-success">
                  <h4>✓ Successful run for comparison: {ref_key[0]} / {ref_key[1]}
                    &nbsp;<span class="badge-ok">correct</span></h4>
                  <p><strong>Answer:</strong> {ref_vd['answer']}</p>
                  <p><strong>Search chain ({ref_vd['searches_made']} searches)</strong></p>
                  {_search_chain_html(ref_vd['search_steps'])}
                </div>"""
            else:
                ref_html = "<p class='no-search'>No successful run found for this question.</p>"

            failures_html += f"""
            <div class="card failure">
              <h3>Q{qid} — {model} / {variant}</h3>
              <p><strong>Question:</strong> {m['question']}</p>
              <p><strong>Expected:</strong> <span class="expected">{m['expected']}</span>
                 &nbsp;|&nbsp; <strong>Got:</strong> <span class="wrong">{vd['answer']}</span></p>
              <p class="reasoning"><em>Judge: {vd['reasoning']}</em></p>
              <div class="two-col">
                <div class="col-fail">
                  <h4>✗ Failed run: {model} / {variant}
                    &nbsp;<span class="badge-fail">wrong</span></h4>
                  <p><strong>Search chain ({vd['searches_made']} searches)</strong></p>
                  {_search_chain_html(vd['search_steps'])}
                </div>
                <div class="col-ref">
                  {ref_html}
                </div>
              </div>
            </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Eval Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 40px auto; padding: 0 20px; color: #222; }}
  h1 {{ border-bottom: 2px solid #333; padding-bottom: 8px; }}
  h2 {{ margin-top: 48px; border-bottom: 1px solid #ccc; padding-bottom: 6px; }}
  h4 {{ margin: 12px 0 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
  th, td {{ border: 1px solid #ccc; padding: 8px 12px; vertical-align: top; }}
  th {{ background: #f0f0f0; }}
  .card {{ border: 1px solid #ddd; border-radius: 6px; padding: 16px; margin-bottom: 20px; }}
  .card h3 {{ margin-top: 0; }}
  .expected {{ font-weight: bold; color: #1a6e1a; }}
  .wrong {{ font-weight: bold; color: #c0392b; }}
  .reasoning {{ color: #555; font-size: 0.9em; }}
  .badge {{ background: #555; color: #fff; border-radius: 10px; padding: 2px 8px; font-size: 0.8em; }}
  .inner {{ width: 100%; font-size: 0.9em; }}
  .search-step {{ background: #f8f8f8; border-left: 3px solid #aaa; padding: 8px 12px; margin: 8px 0; border-radius: 3px; }}
  .search-query {{ font-size: 0.9em; margin-bottom: 6px; }}
  .search-results {{ font-size: 0.8em; color: #444; white-space: pre-wrap; word-break: break-word; }}
  .no-search {{ color: #999; font-size: 0.85em; }}
  code {{ background: #e8e8e8; padding: 2px 5px; border-radius: 3px; font-size: 0.9em; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }}
  .col-fail {{ border-left: 4px solid #e74c3c; padding-left: 12px; }}
  .col-ref {{ border-left: 4px solid #27ae60; padding-left: 12px; }}
  .ref-success {{ height: 100%; }}
  .badge-ok {{ background: #27ae60; color: #fff; border-radius: 10px; padding: 2px 8px; font-size: 0.75em; }}
  .badge-fail {{ background: #e74c3c; color: #fff; border-radius: 10px; padding: 2px 8px; font-size: 0.75em; }}
</style>
</head>
<body>
<h1>Evaluation Report</h1>

<h2>Accuracy by Model &amp; Prompt Variant</h2>
<table>
  <tr><th>Model</th>{''.join(f'<th>{v}</th>' for v in VARIANTS)}</tr>
  {''.join(
      "<tr><td><b>" + mdl + "</b></td>" +
      "".join(acc_cell(mdl, v) for v in VARIANTS) +
      "</tr>"
      for mdl in models
  )}
</table>

<h2>High Variance Questions</h2>
<p style="color:#555;font-size:0.9em">Questions where different models or prompts disagreed — sorted by variance score.</p>
{variance_html or '<p>No variance found (all models agreed on every question).</p>'}

<h2>Failure Drill-Down</h2>
<p style="color:#555;font-size:0.9em">Every incorrect answer with full search chain.</p>
{failures_html or '<p>No failures found.</p>'}

</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    print(f"HTML saved → {output_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def run(judgements_path: str = "judgements.json"):
    judgements = load(judgements_path)
    data, meta = pivot(judgements)
    build_csv(data, meta)
    build_html(data, meta)


if __name__ == "__main__":
    run()
