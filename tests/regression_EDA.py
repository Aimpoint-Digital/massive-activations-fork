import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Load your data
df = pd.read_csv("fitted_param_dataset.csv")

# Get param columns
param_cols = [col for col in df.columns if col.startswith("param_")]

# Create folder for log plots
os.makedirs("param_log_plots", exist_ok=True)

# Loop through each parameter and generate log plot
for param in param_cols:
    values = df[param].copy()
    
    # Avoid negatives (if they exist)
    if (values < 0).any():
        print(f"⚠️ Skipping {param} due to negative values.")
        continue
    
    # Apply log1p for stability with small values and zeros
    log_values = np.log1p(values)

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(df["layer_index_norm"], log_values, marker='o', linestyle='-', label=f"log1p({param})")
    plt.title(f"log1p({param}) vs Layer Index")
    plt.xlabel("Layer Index (Normalized)")
    plt.ylabel(f"log1p({param})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"param_log_plots/{param}_log1p_vs_layer.png", dpi=300)
    plt.close()

print("✅ Log-normalized plots saved in 'param_log_plots'.")
