import numpy as np
import matplotlib.pyplot as plt
import json

file_path = 'results.json'
with open(file_path, 'r') as f:
    results = json.load(f)

k_candidates = results['k_candidates']
accuracies = results['accuracies']
nmls = results['nmls']
ces = results['ces']

plt.plot(k_candidates, accuracies, marker='o', label='Accuracy')
plt.legend()
plt.title('KNN Classification Accuracy')
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.savefig(f'knn_accuracy.png')
plt.show()
plt.plot(k_candidates, nmls, marker='o', label='NML')
plt.title('KNN Classification Normalized Mutual Information')
plt.xlabel('k')
plt.ylabel('NML')
plt.savefig(f'knn_nml.png')
plt.show()
plt.plot(k_candidates, ces, marker='o', label='CE')
plt.title('KNN Classification Confusion Entropy')
plt.xlabel('k')
plt.ylabel('CE')
plt.savefig(f'knn_ce.png')
plt.show()