import torch
from transformers import GPTNeoXForCausalLM, AutoTokenizer
import json

# List of checkpoints to baseline against
checkpoint_set = ["step28000"]
# Model base
base = "pythia-1b"

# Load quantitative reasoning set
with open('quantitative_reasoning.json', 'r') as f:
    test_data = json.load(f)
test_items = test_data['test_items']

for checkpoint in checkpoint_set:
    # Load checkpoint
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/{base}",
        revision=checkpoint,
        cache_dir=f"./{base}/{checkpoint}"
    )
    
    # Get tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        f"EleutherAI/{base}",
        revision=checkpoint,
        cache_dir=f"./{base}/{checkpoint}"
    )
    
    # Perform eval on item
    for item in test_items:
        # Get Q/A set
        input_text = item["input"]
        expected = item["expected_completion"]
        alternatives = item["alternatives"]
        
        # Tokenize the input
        inputs = tokenizer(input_text, return_tensors="pt")
        
        # Generate completion
        outputs = model.generate(
            inputs.input_ids, 
            max_length=inputs.input_ids.shape[1] + 50,  # Add some extra tokens for generation
            num_return_sequences=1
        )
        
        # Decode the generated text
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Compare with expected completion
        print(f"Input: {input_text}")
        print(f"Generated: {generated_text}")
        print(f"Expected: {expected}")
        print("Match:", generated_text.strip() in [expected] + alternatives)
        print("-" * 50)