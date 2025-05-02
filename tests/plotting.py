import json
import os
import matplotlib.pyplot as plt

# Function to load evaluation results and extract correctness percentages
def load_correctness_percentages(filepath, recalculate=False):
    with open(filepath, 'r') as f:
        data = json.load(f)

    if recalculate:
        # Recalculate correctness from individual results
        output = {}
        for checkpoint, content in data.items():
            results = content["results"]
            total = len(results)
            correct = sum(1 for r in results if r["is_correct"]["is_correct"])
            percentage = (correct / total) * 100 if total > 0 else 0.0
            output[checkpoint] = percentage
    else:
        # Use stored correctness percentages
        output = {
            checkpoint: stats["correctness_percentage"]
            for checkpoint, stats in data.items()
        }

    return output

# File paths
linguistic_file = "pythia-1b_binary_evaluation_results_qualitative.json"
quantitative_file = "pythia-1b_binary_evaluation_results.json"

# Load results
linguistic_results = load_correctness_percentages(linguistic_file, recalculate=True)
quantitative_results = load_correctness_percentages(quantitative_file, recalculate=False)

# Prepare data
steps = sorted(linguistic_results.keys(), key=lambda x: int(x.replace("step", "")))
linguistic_scores = [linguistic_results[step] for step in steps]
quantitative_scores = [quantitative_results[step] for step in steps]

# Plot
plt.figure(figsize=(10, 6))
plt.plot(steps, linguistic_scores, marker='o', label='Linguistic Reasoning')
plt.plot(steps, quantitative_scores, marker='s', label='Quantitative Reasoning')
plt.xlabel("Checkpoint Step")
plt.ylabel("Correctness Percentage")
plt.title("Correctness Percentage vs. Checkpoint Step")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
