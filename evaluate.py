import csv
import json
from agent import run_agentic_search, query_tavily_directly
from new_questions import new_questions_dataset as test_dataset

# Define the models you want to evaluate
models_to_test = [
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    #"anthropic/claude-3-5-sonnet-20241022"
]

def run_evaluation():
    results = []
    all_search_steps = []

    for model in models_to_test:
        print(f"Starting evaluation for model: {model}")
        for item in test_dataset:
            print(f"  Running Question {item['id']}...")

            output = run_agentic_search(model_name=model, user_question=item["question"])
            steps = output.get("search_steps", [])

            all_search_steps.append({
                "model": model,
                "question_id": item["id"],
                "steps": steps
            })

            results.append({
                "model": model,
                "question_id": item["id"],
                "question": item["question"],
                "agent_answer": output["answer"],
                "expected": item["expected"],
                "searches_made": output["search_queries_count"],
                "tokens_used": output["total_tokens"],
                "tavily_queries": " | ".join(s["tavily_query"] for s in steps)
            })

    for item in test_dataset:
        print(f"  Running Question {item['id']}...")

        output = query_tavily_directly(item["question"])
        all_search_steps.append({
            "model": "Tavily Direct",
            "question_id": item["id"],
            "steps": [{"iteration": 1, "model_thought": "", "tavily_query": item["question"], "tavily_results": output.get("tavily_ai_answer", "")}]
        })

        results.append({
            "model": "Tavily Direct",
            "question_id": item["id"],
            "question": item["question"],
            "agent_answer": output.get("tavily_ai_answer", ""),
            "expected": item["expected"],
            "searches_made": 1,
            "tokens_used": 0,
            "tavily_queries": item["question"]
        })

    with open("eval_results.csv", mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    with open("eval_search_steps.json", mode="w", encoding="utf-8") as file:
        json.dump(all_search_steps, file, ensure_ascii=False, indent=2)

    print("Evaluation complete! Results saved to eval_results.csv and eval_search_steps.json")

if __name__ == "__main__":
    run_evaluation()