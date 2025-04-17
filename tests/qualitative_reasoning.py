import torch
from transformers import GPTNeoXForCausalLM, AutoTokenizer
import json
from utils import DebugMistralJudge

def evaluate_model_generations(checkpoint_set, base, test_data_path):
    """
    Evaluate model generations using Mistral as a binary correctness judge
    
    :param checkpoint_set: List of model checkpoints to evaluate
    :param base: Base model name
    :param test_data_path: Path to JSON file with test items
    """
    # Initialize Mistral judge
    mistral_judge = DebugMistralJudge()
    
    # Load test data
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # Evaluation results storage
    evaluation_results = {}
    
    for checkpoint in checkpoint_set:
        # Load model and tokenizer
        model = GPTNeoXForCausalLM.from_pretrained(
            f"EleutherAI/{base}",
            revision=checkpoint,
            cache_dir=f"./{base}/{checkpoint}"
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            f"EleutherAI/{base}",
            revision=checkpoint,
            cache_dir=f"./{base}/{checkpoint}"
        )
        
        # Store results for this checkpoint
        checkpoint_results = []

        # Counter setup
        total_questions = sum(
            len(questions)
            for subcategories in test_data["categories"].values()
            for questions in subcategories.values()
        )
        
        # Evaluate each test item
        count = 0
        for category_name, subcategories in test_data["categories"].items():
            for subcategory_name, questions in subcategories.items():
                for item in questions:      
                    print(f"Progress: {count}/{total_questions}")  
                    print(f"[{category_name} > {subcategory_name}] Q{item['id']}: {item['input']}")    
                    input_text = item["input"]
                    expected = item["expected_completion"]
                    alternatives = item.get("alternatives", [])
                    possible_answers = [expected] + alternatives

                    print(f"Model input: {input_text}")
                    
                    # Tokenize input
                    inputs = tokenizer(input_text, return_tensors="pt")
                    
                    # Generate completion
                    outputs = model.generate(
                        inputs.input_ids, 
                        max_length=inputs.input_ids.shape[1] + 250,
                        num_return_sequences=1
                    )

                    # Decode the entire generated sequence
                    full_generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    # Slice to get only the newly generated part
                    generated_text = full_generated_text[len(input_text):]

                    print(f"Generated text: {generated_text}")
                    
                    # Get Mistral's binary correctness judgment
                    is_correct = mistral_judge.judge_correctness(
                        input_text, 
                        generated_text, 
                        possible_answers
                    )

                    print(f"Judgement: {is_correct}")
                    
                    # Prepare result
                    result = {
                        "input": input_text,
                        "generated": generated_text,
                        "possible_answers": possible_answers,
                        "is_correct": is_correct
                    }
                    
                    checkpoint_results.append(result)

                    count += 1
        
        # Calculate percentage of correct generations
        total_items = len(checkpoint_results)
        correct_items = sum(1 for result in checkpoint_results if result['is_correct']['is_correct'])
        correctness_percentage = (correct_items / total_items) * 100
        
        # Print percentage of correct generations
        print(f"\nCheckpoint {checkpoint}:")
        print(f"Correct Generations: {correct_items}/{total_items}")
        print(f"Correctness Percentage: {correctness_percentage:.2f}%")
        
        # Store results for this checkpoint
        evaluation_results[checkpoint] = {
            "results": checkpoint_results,
            "total_items": total_items,
            "correct_items": correct_items,
            "correctness_percentage": correctness_percentage
        }
    
    # Save detailed results
    with open(f"{base}_binary_evaluation_results_qualitative.json", "w") as f:
        json.dump(evaluation_results, f, indent=2)
    
    return evaluation_results

# Example usage
if __name__ == "__main__":
    checkpoint_set = ["step64", "step1000", "step2000", "step4000", "step28000", "step70000"]
    base = "pythia-1b"
    test_data_path = "linguistic_reasoning_test_set_final.json"
    
    results = evaluate_model_generations(
        checkpoint_set, 
        base, 
        test_data_path
    )