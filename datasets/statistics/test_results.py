import json
import os
import matplotlib.pyplot as plt
import numpy as np

# Load test results from JSON
json_path = r"e:\Github\pose\datasets\statistics\voxelnext2.json"
with open(json_path, 'r') as f:
    results = json.load(f)

# Initialize dictionary: each category key maps to a dict for six metrics
errors_by_category = {}  # { category: {0: [], 1: [], ... 5: []} }

for key, values in results.items():
    parts = key.strip('/').split('/')
    if len(parts) >= 4:
        category_field = parts[3].strip()
        tokens = [tok.strip() for tok in category_field.split('+')]
        # Check if tokens all belong to ISMR grouping
        if all(tok in {"bot_1", "bot_2", "side_1", "side_2", "top_1", "top_2"} for tok in tokens):
            final_category = "ISMR"
        else:
            plus_count = category_field.count('+')
            if plus_count > 0:
                final_category = "Combination"
            else:
                final_category = category_field
        if final_category not in errors_by_category:
            errors_by_category[final_category] = {i: [] for i in range(6)}
        for i in range(6):
            errors_by_category[final_category][i].append(values[i])

# Define metric labels corresponding to the six error values.
metric_labels = ["Position", "rx", "ry", "rz", "theta1", "theta2"]

# Create a single figure with subplots for all metrics (2 rows x 3 columns)
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
axs = axs.flatten()
sorted_categories = sorted(errors_by_category.keys())
for i, label in enumerate(metric_labels):
    data = [errors_by_category[cat][i] for cat in sorted_categories]
    axs[i].boxplot(data, labels=sorted_categories)
    # Annotate each category with mean and std
    for j, cat in enumerate(sorted_categories):
        cat_data = errors_by_category[cat][i]
        if cat_data:
            mean_val = np.mean(cat_data)
            std_val = np.std(cat_data)
            y_pos = max(cat_data)
            axs[i].text(j+1, y_pos, f"{mean_val:.2f}\n±{std_val:.2f}", 
                        ha='center', va='bottom', fontsize=8, color='blue')
    axs[i].set_ylabel(f"{label} Error")
    axs[i].set_title(f"{label} Errors")
    axs[i].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()