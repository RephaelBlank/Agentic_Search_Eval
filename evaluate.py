import csv
import json
from agent import run_agentic_search, query_tavily_directly

# Define the evaluation dataset
test_dataset = [
    {"id": 1, "question": "Who won the most recent Super Bowl (in 2026), and what was the final score?", "expected": "Kansas City Chiefs"}, # Dynamic prompt example
    {"id": 2, "question": "Compare the current CEO of Microsoft and Apple. Are they both born in the US?", "expected": "No (Satya Nadella was born in India)"}, # Multi-hop example
    
    {
        "id": 3,
        "question": "Who is the current Prime Minister of France as of May 2026, and which political party do they belong to?",
        "expected": "Gabriel Attal"  # Testing temporal accuracy and recent political shifts
    },
    {
        "id": 4,
        "question": "Compare the closing stock prices of Nvidia (NVDA) and Apple (AAPL) on the first trading day of May 2026. Which stock had a higher percentage growth compared to its price exactly one year prior?",
        "expected": "Nvidia"  # Testing multi-step data retrieval and mathematical reasoning
    },
    {
        "id": 5,
        "question": "Which film won the Palme d'Or at the Cannes Film Festival in 2025, and who was the president of the jury that awarded it?",
        "expected": "The Seed of the Sacred Fig / Greta Gerwig"  # Testing conflict resolution and entity linking
    },
    {
        "id": 6,
        "question": "Compare the flagship AI model released by Anthropic in early 2026 with OpenAI's latest reasoning model. Which one officially boasts a larger context window in its technical documentation?",
        "expected": "Anthropic"  # Testing information extraction from recent technical specifications
    },
    {
        "id": 7,
        "question": "Find the current CEO of Starbucks (in 2026) and the current CEO of Chipotle. Did either of them ever hold the CEO position at the other company?",
        "expected": "Yes, Brian Niccol"  # Testing cross-referencing of historical corporate roles
    }
]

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