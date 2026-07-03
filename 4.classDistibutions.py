import seaborn as sns
from collections import Counter

# Count labels
label_counts = Counter(y)
plt.figure(figsize=(8, 4))
sns.barplot(x=list(label_counts.keys()), y=list(label_counts.values()))
plt.title("Class Distribution in Training Set")
plt.xticks(rotation=45)
plt.show()

# Show 2 images per class
plt.figure(figsize=(12, 8))
class_seen = set()
samples_shown = 0

for i in range(len(X)):
    label = y[i]
    if y.tolist().count(label) > 0 and label not in class_seen:
        class_seen.add(label)
        plt.subplot(2, 4, samples_shown + 1)
        plt.imshow(X[i].reshape(48, 48), cmap='gray')
        plt.title(label)
        plt.axis('off')
        samples_shown += 1
    if samples_shown >= 8:
        break
plt.tight_layout()
plt.show()