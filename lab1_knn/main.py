import numpy as np
import matplotlib.pyplot as plt
import json
import os
import datetime
from ReadData import read_data
from ReadData import generate_new_data
from KNN import knn
from Calculate import normolized_mutual_information
from Calculate import confusion_entropy

def knn_classification(data, k):

    data_n = data.shape[0]
    correct_samples = 0
    predicted_class = []
    true_class = []

    for i in range(data_n):
        test_instance = data[i][: -10]
        test_label = data[i][-10 :]
        train_data = np.delete(data, i, axis=0)
        predicted_label = knn(train_data, test_instance, k)
        print(predicted_label, end = ' ')
        if np.array_equal(predicted_label, test_label):
            correct_samples += 1
            print('\t Correct')
        else:
            print('\t Wrong')

        predicted_class.append(np.argmax(predicted_label))
        true_class.append(np.argmax(test_label))

    accuracy = correct_samples / data_n
    print(f'Accuracy: {accuracy * 100:.2f}%') 

    nml = normolized_mutual_information(true_class, predicted_class)
    print(f'Normalized Mutual Information: {nml:.4f}')

    ce = confusion_entropy(true_class, predicted_class)
    print(f'Confusion Entropy: {ce:.4f}')

    return accuracy, nml, ce

def basic_knn_test():
    file_path = 'semeion.data'
    k_candidates= [3, 5, 7, 9, 11, 13]

    accs = []
    nmls = []
    ces = []
    
    for k in k_candidates:
        print(f'k = {k}:')
        data = read_data(file_path)
        acc, nml, ce = knn_classification(data, k)
        accs.append(acc)
        nmls.append(nml)
        ces.append(ce)
        print('-------------------------')

    time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') 
    dir_name = f'results_{time}'
    os.mkdir(dir_name)

    plt.plot(k_candidates, accs, marker='o')
    plt.xlabel('k')
    plt.ylabel('Accuracy')
    plt.title('KNN Classification Accuracy')
    plt.legend()
    plt.savefig(f'{dir_name}/knn_accuracy.png')
    plt.close()
    
    plt.plot(k_candidates, nmls, marker='o')
    plt.xlabel('k')
    plt.ylabel('Normalized Mutual Information')
    plt.title('KNN Classification Normalized Mutual Information')
    plt.legend()
    plt.savefig(f'{dir_name}/knn_nml.png')
    plt.close()

    plt.plot(k_candidates, ces, marker='o')
    plt.xlabel('k')
    plt.ylabel('Confusion Entropy')
    plt.title('KNN Classification Confusion Entropy')
    plt.legend()
    plt.savefig(f'{dir_name}/knn_ce.png')
    plt.close()
    
    results = {
        'time': time,
        'k_candidates': k_candidates,
        'accuracies': accs,
        'nmls': nmls,
        'ces': ces
    }

    with open(f'{dir_name}/results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
def knn_with_rotate_data():
    file_path = 'semeion.data'
    k = 9
    
    data = read_data(file_path)
    new_data = generate_new_data(data)
    combined_data = np.vstack((data, new_data))
    print(f'Original samples: {data.shape[0]}')
    print(f'Augmented samples: {new_data.shape[0]}')
    print(f'Total samples after augmentation: {combined_data.shape[0]}')

    acc, nml, ce = knn_classification(combined_data, k)
    print(f'Accuracy with rotated data: {acc * 100:.2f}%')
    print(f'Normalized Mutual Information with rotated data: {nml:.4f}')
    print(f'Confusion Entropy with rotated data: {ce:.4f}')
    
if __name__ == "__main__":
    knn_with_rotate_data()