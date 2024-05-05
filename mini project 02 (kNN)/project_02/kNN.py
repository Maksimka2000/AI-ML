from cmath import sqrt
from collections import Counter

points = {}
with open("iris.data", "r") as file:
    for line in file:
        values = line.strip().split(',')
        #
        # print(type(values))
        # print(values)
        # print(values[-1])
        # print(values[:-1])
        #
        key = values[-1]
        print('\n')
        if key in points:
            points[key].append(values[:-1])
        else:
            points[key] = [values[:-1]]

for key, value in points.items():
    points[key] = [[float(num) for num in sublist] for sublist in value]
print("="*66, " Given data: ", '\nloaded data is: ', points)

new_point = [4.7, 3.1, 0.4, 0.3]
# new_dimensions = input("enter values separeted by comms:")
# new_point = [float(x) for x in new_dimensions.split(',')]
# print(new_point)
print('your entered dimensions of the dataset: ', new_point)

def euclidean_distance(a, b):
    i = 0
    sum = 0
    while i < len(a):
        sum += (a[i] - b[i]) ** 2
        i += 1
    result = sqrt(sum).real
    return result

class kNN:
    def __init__(self, k):
        self.k = k
        self.point = None
        self.categories = []
    def fill(self, points):
        self.points = points
    def predict(self, new_point):
        distances = []

        for category in self.points:
            for point in self.points[category]:
                # print(point, new_point)
                distance = euclidean_distance(point, new_point)
                distances.append([distance, category])

        print("="*66, " Result of the prediction method calculations: ", "\ndistances: ", distances)
        print("sorted distances: ", sorted(distances))
        print("", sorted(distances)[:self.k])
        categories = [category[1] for category in sorted(distances)[:self.k]]
        self.categories = categories
        print("categories: ", self.categories)
        # print(Counter(categories))
        # print(Counter(categories).most_common(1))
        # print(Counter(categories).most_common(1)[0])
        # print(Counter(categories).most_common(1)[0][0])
        result = Counter(categories).most_common(1)[0][0]
        return result
    def getCategories(self):
        return self.categories

def accuracyCounter(result, categories):
    match = 0
    for word in categories:
        if (result is word):
            match += 1
    return match / len(categories)

output = kNN(3) #number of nearest neighbors
output.fill(points)
result = output.predict(new_point)
print("="*66," Results for the entered dimensions of new flower is: ","\nresult is: ", result)
print("accuracy is: ", accuracyCounter(result, output.getCategories()))
print("="*66, " Continue: ")


ifYes = input("do you want to try iris.test.data??? Print yes: ")
if (ifYes == 'yes'):
    newTestData = []
    with open("iris.test.data", "r") as file:
        i = 0
        correct = 0
        accuracySum = 0
        for line in file:
            values = line.strip().split(",")
            newTestData.append([float(value) for value in values[:4]])
            new_point = newTestData[i]
            i += 1
            result = output.predict(new_point)
            print("result is: ", result)
            accuracy = accuracyCounter(result, output.getCategories())
            print("accuracy is: ", accuracy)
            accuracySum += accuracy
        print(accuracySum, i)
    accuracyTotal = (accuracySum/(i+1))
    print("="*66, "final Total accuracy", "\nTotal accuracy out of ", i+1, "flowers tested is: ", accuracyTotal*100, "%")




























# visualization
# ax = plt.subplot()
# ax.grid(True, color="#323232")
# ax.set_facecolor("black")
# ax.figure.set_facecolor("#121212")
# ax.tick_params(axis="x", color="white")
# ax.tick_params(axis="y", color="white")
#
# for point in points['Iris-setosa']:
#     ax.scatter(point[2], point[1], color="#104DCA", s=60)
#
# for point in points['Iris-versicolor']:
#     ax.scatter(point[2], point[1], color="#FF0000", s=60)
#
# for point in points['Iris-virginica']:
#     ax.scatter(point[2], point[1], color="#141414", s=60)
#
# # new_class = output.predict(new_point)
# # color = "#FF0000" if new_class == "red" else "#104DCA"
# ax.scatter(new_point[2], new_point[1], color="#104DCA", marker="*", s=200, zorder=100)
#
#
# for point in points['Iris-setosa']:
#     ax.plot([new_point[2], point[2]], [new_point[1], point[1]], color="#014DCA", linestyle="--", linewidth=1)
#
# for point in points['Iris-versicolor']:
#     ax.plot([new_point[2], point[2]], [new_point[1], point[1]], color="#FF0000", linestyle="--", linewidth=1)
#
# for point in points['Iris-virginica']:
#     ax.plot([new_point[2], point[2]], [new_point[1], point[1]], color="#141414", linestyle="--", linewidth=1)
#
#
# plt.show()
