import numpy as np
import pprint
import arff
import cv2

def read_data(file_path):
    results_list = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            numbers = np.array(list(map(float, line.strip().split())))
            results_list.append(numbers)
    results = np.array(results_list)
    return results

def data2arff(data_path, file_path):
    data = []
    with open(data_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            numbers = list(map(float, line.strip().split()))
            class_label = np.argmax(numbers[-10:])
            numbers = numbers[:-10] + [class_label]
            data.append(numbers)
    arff_data = {
        'description': '',
        'relation': 'semeion',
        'attributes': [(f'f{i}', 'REAL') for i in range(256)] + [('class', 'REAL')],
        'data': data
    }
    with open(file_path, 'w') as f:
        arff.dump(arff_data, f)

def rotate_image(image, angle):
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))
    return rotated

def generate_new_data(data):
    new_data = []
    for instance in data:
        image = instance[:-10].reshape(16, 16).astype(np.uint8)
        label = instance[-10:]
        for angle in [-10, -5, 5, 10]:
            rotated_image = rotate_image(image, angle)
            if not np.array_equal(rotated_image, image):
                new_instance = np.concatenate((rotated_image.flatten(), label))
                new_data.append(new_instance)
    new_data = np.array(new_data)
    return new_data

if __name__ == "__main__":
    file_path = 'semeion.data'
    arff_path = 'semeion.arff'
    data2arff(file_path, arff_path)