import csv
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def readFileIntoDictionary(file_name):
    data = {}
    with open(file_name, 'r') as file:
        reader = csv.reader(file)
        for case in reader:
            key = case[0]
            if key not in data:
                data[key] = []
            data[case[0]].append(case[1:])
    return data


def generateListOfOccurances(data):

    # rotate the input data in order rows = columns, columns = rows
    rotate_data = []
    for j in range(len(data[0])): # 22
        column = []
        for i in range(len(data)): # 3000
            value = data[i][j]
            column.append(value)
        column = sorted(column)
        rotate_data.append(column)

    # taking the unique  values from the rotated data using set
    all_attribute_in_column = []
    for row in rotate_data:
        set1 = set()
        for element in row:
            set1.add(element)
        set1 = sorted(set1)
        all_attribute_in_column.append(list(set1))

    # forming histogram usnig dictionary. how many times each unique value will occur in every column
    list_of_occurances = []
    for column, attribute in zip(rotate_data, all_attribute_in_column):
        histogram_dict = {}
        for unique_val in attribute:
            histogram_dict[unique_val] = column.count(unique_val)
        list_of_occurances.append(histogram_dict)

    return list_of_occurances


print("="*50, " BEGINGING OF LEARNING PROCEDURE", "="*50 )
data = readFileIntoDictionary("agaricus-lepiota.data")
list_the_keys = list(data.keys())
print("Decision attributes from the learning data: ", list_the_keys)

histogram1 = generateListOfOccurances(data[list_the_keys[0]])
histogram2 = generateListOfOccurances(data[list_the_keys[1]])
print("histogram for the ", list_the_keys[0], ": ", histogram1, "\nhistogram for the ", list_the_keys[1], ": ", histogram2)

len1 = len(data[list_the_keys[0]])
len2 = len(data[list_the_keys[1]])
all_cases = len1 + len2
print("number of the ", list_the_keys[0], " cases in the data: ", len1, "\nnumber of the ", list_the_keys[1], " cases in the data: ", len2, "\nall cases in the data: ", all_cases)

prob1= len1 / (all_cases)
prob2 = len2 / (all_cases)
print(" P(", list_the_keys[0], "): ", prob1, "\n P(", list_the_keys[1], "): ", prob2)
print("="*50, " LEARNING PROCEDURE IS FINISHED AND READY TO CLASSIFY NEW CASES", "="*50)

def makePrediction(input):
    print("example input: ", input)
    output1 = calculateProbability(input, histogram1, len1, prob1)
    output2 = calculateProbability(input, histogram2, len2, prob2)
    print("prob of", list_the_keys[0], ": ", "{:.20f}".format(output1), "\nprob of", list_the_keys[1], ": ", "{:.20f}".format(output2))
    if output1 > output2:
        print("result is: ", list_the_keys[0])
        return list_the_keys[0]
    else:
        print("result is: ", list_the_keys[1])
        return list_the_keys[1]


def calculateProbability(input, histogram, len_of_cases, prob):

    # calculat P(values|yes) and p(value|no)
    list_of_values = []
    for value, histogram_val in zip(input, histogram):
        if value in histogram_val:
            list_of_values.append(histogram_val[value] / len_of_cases)
        else:
            #provide smoothing
            list_of_values.append(1 / ((len(histogram_val)) + len_of_cases))

    # multiply everything
    result = 1;
    for value in list_of_values:
        result *= value

    # multiply by P(yes) or P(no)
    result = result * prob

    return result

def printPredictionFromListData(train_data):
    list_the_keys_2 = list(train_data.keys())
    accuracy_counter = 0;
    itteration = 1
    confussion_matrix = []
    for key in list_the_keys_2:
        row = [0, 0]
        for case in train_data[key]:
            print("-"*50, "making prediction for decision attribute:", key, "  |  iteration numer:",  itteration, "-"*50)
            output = makePrediction(case)
            expected_output = key
            print("expected output is: ", expected_output)
            itteration += 1
            if (output == expected_output):
                row[0] += 1
            else:
                row[1] += 1
        confussion_matrix.append(row)
    confussion_matrix[1].reverse()
    return confussion_matrix


def printConfusionMatrixAndDetails(confusion_matrix):
    # classifeid as  |  positive |  negative  |
    # -----------------------------------------
    #       positive |   TP      |    FN      |
    #       negative |   FP      |    TN      |
    #

    print("\n","-"*50, "your confusion matrix", "-"*50)
    for row in confusion_matrix:
        print(row)

    TP = confusion_matrix[0][0]
    FN = confusion_matrix[0][1]
    FP = confusion_matrix[1][0]
    TN = confusion_matrix[1][1]

    accuracy = (TP + TN) / (TP + TN + FN + FP)  #
    precision = TP / (TP + FP)  # ration among of correctly classified and classified as positive
    recall = TP / (TP + FN)  # ration among of correctly classified and all positive cases
    F_measure = (2 * precision * recall) / (precision + recall)
    print("accuracy is: ", accuracy * 100, "%")
    print("precision is: ", precision)
    print("recall is: ", recall)
    print("F_measure: ", F_measure)
    print("-" * 120, "\n")





def main():
    # print("="*60)
    # example_input = ["x","s","n","f","n","a","c","b","y","e","?","s","s","o","o","p","n","o","p","o","c","l"] # e expected
    # example_input = ["x","y","n","f","f","f","c","n","b","t","?","s","s","w","w","p","w","o","e","w","v","d"] # p expected
    # makePrediction(example_input)
    # print("="*60)
    #
    print("\n\n\n\n", "="*50, "TESTING AND CLASSIFYING FROM THE agaricus-lepiota.test.data.", "="*50)
    train_data = readFileIntoDictionary("agaricus-lepiota.test.data")
    confusion_matrix = printPredictionFromListData(train_data)
    printConfusionMatrixAndDetails(confusion_matrix)
    print("="*100)

if __name__ == "__main__":
    main()

































# def drawHistogram(histogram1):
#     ## Define layout parameters
#     num_visible = 6  # Number of histograms visible at a time
#     fig_height = 6 * num_visible
#     slider_height = 0.03
#     padding = 0.02
#
#     fig, axs = plt.subplots(nrows=num_visible, ncols=1, figsize=(8, fig_height))
#     plt.subplots_adjust(left=padding, bottom=padding, right=1-padding, top=1-padding, hspace=0.5)
#
#     # Create histograms for each dictionary
#     for idx, data_dict in enumerate(histogram1[:num_visible]):
#         categories = list(data_dict.keys())
#         counts = list(data_dict.values())
#
#         axs[idx].bar(categories, counts)
#         axs[idx].set_ylabel('Counts')
#         axs[idx].set_title(f'Histogram {idx+1}')
#
#         # Add text with exact counts for each bar
#         for i, v in enumerate(counts):
#             axs[idx].text(i, v + 5, str(v), ha='center')
#
#     # Add scrollbar
#     ax_slider = plt.axes([1-padding-slider_height, padding, slider_height, 1-2*padding])
#     slider = Slider(ax_slider, '', 0, len(histogram1) - num_visible, valinit=0, valstep=1, orientation='vertical')
#
#     def update(val):
#         idx = int(slider.val)
#         for i, ax in enumerate(axs):
#             if idx + i < len(histogram1):
#                 data_dict = histogram1[idx + i]
#                 categories = list(data_dict.keys())
#                 counts = list(data_dict.values())
#
#                 ax.clear()
#                 ax.bar(categories, counts)
#                 ax.set_ylabel('Counts')
#                 ax.set_title(f'Histogram {idx + i + 1}')
#
#                 # Add text with exact counts for each bar
#                 for j, v in enumerate(counts):
#                     ax.text(j, v + 5, str(v), ha='center')
#             else:
#                 ax.clear()
#                 ax.set_visible(False)
#         plt.draw()
#
#     slider.on_changed(update)
#
#     plt.show()