# Python
import os
import matplotlib.pyplot as plt

# Set the root directory where your dataset is located
data_root = r"E:\pose-estimation\samples\train_data"
#data_root = r"E:\pose-estimation\samples\all_val_data"
#data_root = r"E:\pose-estimation\samples\test_data"


# Dictionary to hold the count of volumes per category
category_counts = {}

# Iterate through date folders (e.g., ISMR, July 2, July 3, etc.)
for date_folder in os.listdir(data_root):
    date_path = os.path.join(data_root, date_folder)
    if os.path.isdir(date_path):
        # Iterate through category subfolders inside each date folder
        for category_folder in os.listdir(date_path):
            cat_path = os.path.join(date_path, category_folder)
            if os.path.isdir(cat_path):
                # Count .npy files (assuming each volume is saved as a .npy file)
                volume_files = [f for f in os.listdir(cat_path) if f.endswith(".npy")]
                count = len(volume_files)
                category_counts[category_folder] = category_counts.get(category_folder, 0) + count

# First plot: individual categories
categories = list(category_counts.keys())
counts = list(category_counts.values())
total_count = sum(counts)
print("Total volumes count:", total_count)

plt.figure(figsize=(10, 6))
bars = plt.bar(categories, counts, color='skyblue')
plt.xlabel("Category")
plt.ylabel("Number of Volumes")
plt.title("Volumes per Category")
plt.xticks(rotation=90)
plt.tight_layout()

# Annotate each bar with its count
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height, f'{int(height)}',
             ha='center', va='bottom')

plt.show()

# -------------------------------------------------------------
# Second plot: grouped categories
# Define groups and their mapping criteria. Adjust these as needed.
grouped_counts = {
    "Simple": 0,
    "elbow_movement": 0,
    "jaw_movement": 0,
    "occlusion": 0,
    "ofv": 0,
    "mirror": 0,
    "other_objects": 0,
    "2 Artifact": 0,
    "3 Artifact": 0,
    "4 Artifact": 0
}

for category, cnt in category_counts.items():
    cat_lower = category.lower()
    plus_count = cat_lower.count('+')
    if plus_count == 1:
        grouped_counts["2 Artifact"] += cnt
    elif plus_count == 2:
        grouped_counts["3 Artifact"] += cnt
    elif plus_count == 3:
        grouped_counts["4 Artifact"] += cnt
    elif any(x in cat_lower for x in ["bot", "side", "top"]):
        grouped_counts["Simple"] += cnt
    elif "elbow" in cat_lower:
        grouped_counts["elbow_movement"] += cnt
    elif "jaw" in cat_lower:
        grouped_counts["jaw_movement"] += cnt
    elif any(x in cat_lower for x in ["occlusion", "ofv", "mirror", "other_objects"]):
        grouped_counts[cat_lower] += cnt
    else:
        pass

group_names = list(grouped_counts.keys())
group_values = list(grouped_counts.values())

plt.figure(figsize=(8, 5))
group_bars = plt.bar(group_names, group_values, color='salmon')
plt.xlabel("Grouped Category")
plt.ylabel("Number of Volumes")
plt.title("Volumes per Grouped Category")
plt.xticks(rotation=45)
plt.tight_layout()

# Annotate bars with their counts
for bar in group_bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height, f'{int(height)}',
             ha='center', va='bottom')

plt.show()