import pandas as pd
from datasets import load_dataset

def sample_hotpotqa(total_samples=30):
    """
    Loads the HotpotQA validation dataset, filters by reasoning type, 
    and randomly selects an equal number of samples from each type.
    """
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    # Filter by reasoning types: 'bridge' and 'comparison'
    bridge_data = dataset.filter(lambda example: example['type'] == 'bridge')
    comparison_data = dataset.filter(lambda example: example['type'] == 'comparison')
    
    # Calculate samples per type
    samples_per_type = total_samples // 2
    
    # Shuffle (with a fixed seed for reproducibility) and select the subset
    bridge_sample = bridge_data.shuffle(seed=42).select(range(samples_per_type))
    comparison_sample = comparison_data.shuffle(seed=42).select(range(samples_per_type))
    
    # Convert to pandas DataFrames and concatenate
    combined_df = pd.concat([bridge_sample.to_pandas(), comparison_sample.to_pandas()], ignore_index=True)
    
    # Shuffle the final combined DataFrame to mix both types randomly
    final_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return final_df

if __name__ == "__main__":
    import json
    df = sample_hotpotqa(30)
    questions = [
        {"id": i + 1, "question": row["question"], "expected": row["answer"]}
        for i, row in df.iterrows()
    ]
    with open("questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(questions)} questions → questions.json")