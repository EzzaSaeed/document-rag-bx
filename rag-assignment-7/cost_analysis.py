"""Calculate average LLM cost from saved per-answer token usage.

Set INPUT_PRICE_PER_1M and OUTPUT_PRICE_PER_1M to the rates for your selected model.
Prices are deliberately configurable because provider/model prices change.
"""
import json
import os
from pathlib import Path

def main():
    path = Path("results/answer_usage.json")
    if not path.exists():
        print("No results/answer_usage.json yet. Run the app and save at least 10 answer usages.")
        return
    rows = json.loads(path.read_text(encoding="utf-8"))
    input_rate = float(os.getenv("INPUT_PRICE_PER_1M", "0"))
    output_rate = float(os.getenv("OUTPUT_PRICE_PER_1M", "0"))
    if len(rows) < 10:
        print(f"Only {len(rows)} answers recorded; collect 10 for the assignment average.")
    total_in = sum(r.get("prompt_tokens", 0) for r in rows)
    total_out = sum(r.get("completion_tokens", 0) for r in rows)
    n = max(1, len(rows))
    avg_in, avg_out = total_in/n, total_out/n
    avg_cost = (avg_in*input_rate + avg_out*output_rate)/1_000_000
    print(f"Answers measured: {len(rows)}")
    print(f"Average input tokens: {avg_in:.1f}")
    print(f"Average output tokens: {avg_out:.1f}")
    print(f"Average estimated cost per answer: ${avg_cost:.8f}")
    print("Set model-specific prices in INPUT_PRICE_PER_1M and OUTPUT_PRICE_PER_1M before reporting cost.")

if __name__ == "__main__":
    main()
