import csv
import random
from collections import Counter
from math import sqrt


def read_file(file_name):
    data_res = []
    with open(file_name, 'r', encoding="UTF-8") as file:
        readr = csv.reader(file)
        for case in readr:
            row = (case[:-1])
            row_res = []
            for value in row:
                row_res.append(float(value))
            data_res.append(row_res)
    return data_res

def read_file_map(file_name):
    data_map = {}
    with open(file_name, 'r', encoding="UTF-8") as file:
        readr = csv.reader(file)

        for case in readr:
            values = (case[:-1])
            list_values = []
            for value in values:
                list_values.append(float(value))
            key = (case[-1])
            if key not in data_map:
                data_map[key] = []
            data_map[key].append(list_values)

    return data_map



class k_mean_cluster:
    def __init__(self, k=3):
        self.clusters = k
        self.centroids = []
        self.sum_of_distances_from_point_to_centroids = 0

    def init_centroids(self, boundaries):
        centroids = []
        for i in range(self.clusters):
            cluster_point = []
            for boundary in boundaries:
                cluster_point.append(random.uniform(boundary[0], boundary[1]))
            centroids.append(cluster_point)
        print("generated centroids are: ", centroids)
        self.centroids = centroids

    def cluster_specific_example(self, example):
        distances = []
        for centroid in self.centroids:
            distances.append(euclidean_distance(centroid, example))
        index = distances.index(min(distances))


        self.sum_of_distances_from_point_to_centroids += distances[index]; # =========== from task


        return index

    def cluster_from_data(self, data):
        clustered_data = {}
        for example in data:
            cluster_number = self.cluster_specific_example(example);
            if cluster_number not in clustered_data:
                clustered_data[cluster_number] = []
            clustered_data[cluster_number].append(example)
        if(len(clustered_data) == self.clusters):
            print("clusters are: ")
            for cluster_number_with_values in clustered_data.items():
                print(cluster_number_with_values)
            return clustered_data
        else:
            print("not for all clusters examples were asighned so generate new sample of centroids")
            return None



    def update_centroid(self, clustered_data):
        for cluster_number ,values in clustered_data.items():
            sum_vectors = [sum(res) for res in zip(*values)]
            avarage_vector = [res / len(values) for res in sum_vectors]
            self.centroids[cluster_number] = avarage_vector;
        print("centroids updated are: ", self.centroids)


    def cluster(self, data):
        while True:
            self.init_centroids(calculateBoundaries(data))
            prev_sum_of_distances_from_point_to_centroids = -1
            iter = 1
            while (prev_sum_of_distances_from_point_to_centroids != self.sum_of_distances_from_point_to_centroids):
                print("="*90)
                print("iteration ", iter)
                prev_sum_of_distances_from_point_to_centroids = self.sum_of_distances_from_point_to_centroids
                self.sum_of_distances_from_point_to_centroids = 0
                clustered_data = self.cluster_from_data(data)
                if clustered_data is None: break
                self.update_centroid(clustered_data)
                print("prev_sum_of_distances_from_point_to_centroids: ", prev_sum_of_distances_from_point_to_centroids)
                print("sum_of_distances_from_point_to_centroids: ", self.sum_of_distances_from_point_to_centroids)
                iter += 1
            else:
                return clustered_data

def euclidean_distance(v1, v2):
    sum = 0
    for i in range(len(v2)):
        sum += (v1[i] - v2[i]) ** 2
    return sqrt(sum).real


def calculateBoundaries(data):
    transposedMatrix = [list(row) for row in zip(*data)]
    boundaries = []
    for clusterBoudary in transposedMatrix:
        boundaries.append([min(clusterBoudary), max(clusterBoudary)])
    print("boundaries are [min, max] :  ", boundaries)
    return boundaries








data = read_file("iris.data")
# k_value = int(input("print value of k"))
# new_key_mean = k_mean_cluster(k_value)
new_key_mean = k_mean_cluster(3)
clustered_data = new_key_mean.cluster(data)







# Optional:  print measures of cluster homogeneity,

print("=="*50, "\n\n\n\n")


def calculate_cluster_homogeneity(first_map, second_map):
    cluster_homogeneity = {}
    total_samples = sum(len(values) for values in second_map.values())

    for key, values in second_map.items():
        class_counts = Counter()
        for value in values:
            for class_key, class_values in first_map.items():
                if value in class_values:
                    class_counts[class_key] += 1
                    break

        cluster_homogeneity[key] = {class_key: (count / len(values)) * 100 for class_key, count in class_counts.items()}

    return cluster_homogeneity


print("calculated clusters are: ")
for value in clustered_data.items():
    print(value)

print("\n provided data with results are: ")
map_data = read_file_map("iris.data")
for i in map_data.items():
    print(i)

print(" \n measures of cluster homogeneity: ")
cluster_homogeneity = calculate_cluster_homogeneity(clustered_data, map_data)
for cluster, percentages in cluster_homogeneity.items():
    print(f"Cluster {cluster}:")
    for class_key, percentage in percentages.items():
        print(f" claster number {class_key}: {percentage:.2f}%")
    print()
