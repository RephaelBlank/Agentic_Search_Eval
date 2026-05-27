import runner
import judge
import report

print("=" * 50)
print("Step 1/3 — Runner")
print("=" * 50)
runner.run()

print()
print("=" * 50)
print("Step 2/3 — Judge")
print("=" * 50)
judge.run_judge()

print()
print("=" * 50)
print("Step 3/3 — Report")
print("=" * 50)
report.run()

print()
print("Done. Output files: raw_results.json, judgements.json, report.csv, report.html")
