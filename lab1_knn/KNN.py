from Calculate import euclidean_distance
import numpy as np
import pprint

def knn(train_data, test_instance, k=3):
    distance = []
    for train_instance in train_data:
        dist = euclidean_distance(test_instance, train_instance[:-10])
        distance.append((dist, train_instance[-10 :]))
    distance.sort(key = lambda x: x[0]) 
    k_labels = []
    for i in range(k):
        k_labels.append(distance[i][1])
    k_labels = np.array(k_labels)
    label_sum = np.sum(k_labels, axis=0)
    predicted_label = np.zeros(10)
    predicted_label[np.argmax(label_sum)] = 1
    return predicted_label