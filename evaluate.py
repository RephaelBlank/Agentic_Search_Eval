import csv
import json
from agent import run_agentic_search, query_tavily_directly
from new_questions import new_questions_dataset as test_dataset

models_to_test = [
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    #"ollama/llama3",  # adjust model name based on your setup (e.g. "groq/llama3-70b-8192")
]

ANSWER_SUFFIX = " Always answer in as few words as possible — give only the key fact or name, with no preamble, explanation, or full sentences."

prompt_variants = {
    "baseline": (
        "You are an advanced research assistant. Use the web_search_tool dynamically to answer questions accurately based on up-to-date facts."
        + ANSWER_SUFFIX
    ),
    "step_decompose": (
        "You are an advanced research assistant. Before answering, break the question into sub-questions and search for each one separately using the web_search_tool."
        + ANSWER_SUFFIX
    ),
    "confidence": (
        "You are an advanced research assistant. Use the web_search_tool to find information. Only provide a final answer if you are confident it is correct based on the search results. If unsure, search again with a refined query."
        + ANSWER_SUFFIX
    ),
    "min_searches": (
        "You are an advanced research assistant. Always perform at least 2-3 web searches using different query formulations before answering, to verify and cross-check the answer."
        + ANSWER_SUFFIX
    ),
}


def run_evaluation():
    results = []
    all_search_steps = []

    for model in models_to_test:
        for variant_name, system_prompt in prompt_variants.items():
            print(f"Starting evaluation — model: {model}, prompt: {variant_name}")
            for item in test_dataset:
                print(f"  Running Question {item['id']}...")

                output = run_agentic_search(
                    model_name=model,
                    user_question=item["question"],
                    system_prompt=system_prompt,
                )
                steps = output.get("search_steps", [])

                all_search_steps.append({
                    "model": model,
                    "prompt_variant": variant_name,
                    "question_id": item["id"],
                    "steps": steps,
                })

                results.append({
                    "model": model,
                    "prompt_variant": variant_name,
                    "question_id": item["id"],
                    "question": item["question"],
                    "agent_answer": output["answer"],
                    "expected": item["expected"],
                    "searches_made": output["search_queries_count"],
                    "tokens_used": output["total_tokens"],
                    "tavily_queries": " | ".join(s["tavily_query"] for s in steps),
                })

    # Tavily direct baseline (no prompt variant)
    print("Running Tavily Direct baseline...")
    for item in test_dataset:
        print(f"  Running Question {item['id']}...")

        output = query_tavily_directly(item["question"])
        all_search_steps.append({
            "model": "Tavily Direct",
            "prompt_variant": "n/a",
            "question_id": item["id"],
            "steps": [{"iteration": 1, "model_thought": "", "tavily_query": item["question"], "tavily_results": output.get("tavily_ai_answer", "")}],
        })

        results.append({
            "model": "Tavily Direct",
            "prompt_variant": "n/a",
            "question_id": item["id"],
            "question": item["question"],
            "agent_answer": output.get("tavily_ai_answer", ""),
            "expected": item["expected"],
            "searches_made": 1,
            "tokens_used": 0,
            "tavily_queries": item["question"],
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
