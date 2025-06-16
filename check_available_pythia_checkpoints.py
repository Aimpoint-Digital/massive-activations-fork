from huggingface_hub import list_repo_refs

checkpoint_dict = {
"EleutherAI/pythia-14m": None,
"EleutherAI/pythia-70m": None,
"EleutherAI/pythia-160m": None,
"EleutherAI/pythia-400m": None,
"EleutherAI/pythia-1b": None,
"EleutherAI/pythia-1.4b": None,
"EleutherAI/pythia-2.8b": None,
"EleutherAI/pythia-6.9b": None,
"EleutherAI/pythia-12b": None,
}

# Extract checkpoints from Pythia repo
for checkpoint_id in checkpoint_dict.keys():
    print(f"Getting checkpoint list for {checkpoint_id}")
    branches = list_repo_refs(checkpoint_id).branches
    checkpoint_dict[checkpoint_id] = {branch.name for branch in branches if branch.name.startswith("step")} 

# Get reference model's checkpoints
reference_model = list(checkpoint_dict.keys())[0]
reference_checkpoints = checkpoint_dict[reference_model]

# Compare checkpoints for each model
for model, checkpoints in checkpoint_dict.items():
    if checkpoints != reference_checkpoints:
        print(f"Mismatch found in {model}!")
        
        # Print missing and extra checkpoints - ones 14m has but missing doenst
        missing_checkpoints = reference_checkpoints - checkpoints
        extra_checkpoints = checkpoints - reference_checkpoints

        if missing_checkpoints:
            print(f"  Missing checkpoints: {sorted(missing_checkpoints)}")
        if extra_checkpoints:
            print(f"  Extra checkpoints: {sorted(extra_checkpoints)}")

    else:
        print(f"{model} matches reference checkpoints.")

print(f"Model checkpoint: {sorted(reference_checkpoints)}")