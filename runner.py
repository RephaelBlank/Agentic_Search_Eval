import json
from agent import run_agentic_search
import json as _json
with open("questions.json", encoding="utf-8") as _f:
    questions = _json.load(_f)

MODELS = {
    "gpt-4": "openai/gpt-4",
    "llama-3.3-70b": "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo",
}

_SUFFIX = " Answer with just the key fact — no preamble, no full sentences."

PROMPT_VARIANTS = {
    "zero_shot": (
        "You are a research assistant. "
        "Use the web_search_tool to find accurate, up-to-date answers."
        + _SUFFIX
    ),
    "detailed": (
        "You are an expert research assistant. "
        "Use the web_search_tool to search the web. "
        "Before searching, identify what type of information is needed (person, place, event, number, etc.) "
        "and formulate a precise search query. "
        "If the first result is unclear or outdated, search again with a refined query."
        + _SUFFIX
    ),
    "few_shot": (
        "You are a research assistant. Use the web_search_tool to answer questions.\n\n"
        "Here is an example of how to approach a question:\n\n"
        "Question: Which country won the 2023 Rugby World Cup?\n"
        "Thought: I need to search for the 2023 Rugby World Cup winner.\n"
        "Action: web_search_tool('2023 Rugby World Cup winner')\n"
        "Observation: South Africa beat New Zealand 12-11 in the final.\n"
        "Thought: The answer is clear from the search result.\n"
        "Answer: South Africa\n\n"
        "Now follow the same process for the question below."
        + _SUFFIX
    ),
}


def run(output_path: str = "raw_results.json"):
    results = []
    total = len(MODELS) * len(PROMPT_VARIANTS) * len(questions)
    done = 0

    for model_label, model_id in MODELS.items():
        for variant_name, system_prompt in PROMPT_VARIANTS.items():
            for q in questions:
                done += 1
                print(
                    f"[{done}/{total}] "
                    f"{model_label} | {variant_name} | Q{q['id']}"
                )
                output = run_agentic_search(
                    model_name=model_id,
                    user_question=q["question"],
                    system_prompt=system_prompt,
                )
                results.append({
                    "question_id": q["id"],
                    "question": q["question"],
                    "expected": q["expected"],
                    "model": model_label,
                    "prompt_variant": variant_name,
                    "answer": output["answer"],
                    "searches_made": output["search_queries_count"],
                    "tokens_used": output["total_tokens"],
                    "search_steps": output["search_steps"],
                })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(results)} results saved → {output_path}")


if __name__ == "__main__":
    run()
