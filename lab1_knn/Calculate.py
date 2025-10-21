import math
from collections import Counter

def euclidean_distance(vec1, vec2):
    distance = 0.0
    for x, y in zip(vec1, vec2):
        distance += (x - y) ** 2
    return math.sqrt(distance)

def entropy(labels):
    total = len(labels)
    counts = Counter(labels)
    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * math.log(p + 1e-10)
    return ent

def mutual_information(true_labels, predicted_labels):
    total = len(true_labels)
    true_counts = Counter(true_labels)
    pred_counts = Counter(predicted_labels)
    joint_counts = Counter(zip(true_labels, predicted_labels))

    mi = 0.0
    for (true_label, pred_label), joint_count in joint_counts.items():
        p_xy = joint_count / total
        p_x = true_counts[true_label] / total
        p_y = pred_counts[pred_label] / total
        mi += p_xy * math.log(p_xy / (p_x * p_y) + 1e-10)
    return mi

def normolized_mutual_information(true_labels, predicted_labels):

    H_true = entropy(true_labels)
    H_pred = entropy(predicted_labels)
    MI = mutual_information(true_labels, predicted_labels)

    NMI = (2 * MI) / (H_true + H_pred + 1e-10)
    return NMI 

def confusion_entropy(true_labels, predicted_labels):
    total = len(true_labels)
    joint_counts = Counter(zip(true_labels, predicted_labels))

    ce = 0.0
    for _ , joint_count in joint_counts.items():
        p_xy = joint_count / total
        ce -= p_xy * math.log(p_xy + 1e-10)
    return ce