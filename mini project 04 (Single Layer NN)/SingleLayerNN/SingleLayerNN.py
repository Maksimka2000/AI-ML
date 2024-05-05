import csv
import math
import string
from random import random
import numpy as np



def SigmoidFunction(net):
    return 1 / (1 + math.exp(-net)) #fromula of sigmoid unipolar function (continuous)

class Perceptron:
    def __init__(self, learningRate):
        self.learning_rate = learningRate
        self.weights = []
        self.bias = None

    def initializeWeightBias(self, num_of_weight):
        self.weights = [random() for i in range(num_of_weight)]
        self.bias = random()


    def calculateResult(self, input_vector_y):
        net = np.dot(input_vector_y, self.weights) - self.bias
        return SigmoidFunction(net)


    def updateWeights(self, input_vector_y, output_z, expected_output_d):
        scalar = self.learning_rate * (expected_output_d - output_z) * output_z * (1 - output_z)
        changed_input_vector = [scalar * x for x in input_vector_y]
        self.weights = [x + y for x,y in zip(changed_input_vector, self.weights)]

    def updateBias(self, output_z, expected_output_d):
        self.bias = self.bias - self.learning_rate * (expected_output_d - output_z) * output_z * (1 - output_z)


perceptrones_global = []

def provideLearning(data, learning_rate, itteration_n):

    print("Process of training began")

    # create 4 perceptrones of them (4 language)
    perceptrones = [Perceptron(learning_rate) for i in range(4)]
    perceptrones_global.extend(perceptrones) # add perceptrones to global var

    # initialize Wights for all Perceptrones
    for perceptron in perceptrones:
        perceptron.initializeWeightBias(26) #26 len of alphabet


    #process of training repeating itteration_n times
    for i in range(itteration_n):

        # take every case from data
        itteration_error = 0
        for row in data:
            i = 0
            input_vector_y = row[1]
            perceptron_error = 0
            # training every perceptron for each language 1-German 2-Polish ...
            for perceptron in perceptrones:
                expected_output_d = row[0][i]
                i += 1

                output_z = perceptron.calculateResult(input_vector_y)

                perceptron.updateWeights(input_vector_y, output_z, expected_output_d)
                perceptron.updateBias(output_z, expected_output_d)

        #         perceptron_error += (expected_output_d - output_z)**2 ## counting and accumulate error ????????
        #     itteration_error += perceptron_error * (1/2) ## counting and accumulate error   ????????
        # print(itteration_error / len(data)) ## counting and accumulate error (output result of accumulation  ????????

    print("training finished")


dict_of_lang = {                "German": [1, 0, 0, 0],
                                "Polish": [0, 1, 0, 0],
                                "English": [0, 0, 1, 0],
                                "Spanish": [0, 0, 0, 1]}

def provideTesting(data):
    accuracy_counter = 0;
    # output prediction for every row case in the lang.train.csv
    for row in data:
        output_vector_z = []
        input_vector_y = row[1]
        expected_output_d = row[0]
        #calculate output for every perceptron and output put to the output_vector_z
        for perceptron in perceptrones_global:
            output_z = perceptron.calculateResult(input_vector_y)
            output_vector_z.append(output_z)

        #print result
        print("Predicted vector output is: ", "1. German: ", output_vector_z[0], "2. Polish: ", output_vector_z[1], "3. English: ", output_vector_z[2], "4. Sapanish: ", output_vector_z[3])
        print("expected output is: ", next((language for language, vector in dict_of_lang.items() if vector == expected_output_d), None)) # from [1,0,0,0] to "German"

        # change output vector and print taking the largest value from the [0.341, 0.32345, 0.34 ...] adn subsitude with 1 other 0
        max_value_index = output_vector_z.index(max(output_vector_z))
        output_vector_z = [0 for i in range(len(output_vector_z))]
        output_vector_z[max_value_index] = 1
        print("Predicted output is:", next((language for language, vector in dict_of_lang.items() if vector == output_vector_z), None)) # from [1,0,0,0] to "German"

        # count only cases which are predicted correctly
        if(expected_output_d == output_vector_z): accuracy_counter += 1

    #print accuracy
    print("\n\nAccuracy of the test is: ",   (accuracy_counter / len(data))*100, "%")
    print(accuracy_counter, " out of ", len(data))


#    READ and format data from file
def readFile(file_name):
    data = []
    with open(file_name, "r", encoding="UTF-8") as file:
        alphabet = [char for char in string.ascii_lowercase]  #

        reader = csv.reader(file)                            #
        for row in reader:


            # forming the patern of Expected output vector [0,0,0,0] for every language
            extectdOutput = dict_of_lang.get(row[0])



            # counting down each char form alphabet adn put into the list like [a-5, b-8, c-9 ...] but without letters, just numbers [12, 44, 22, 34 ...]
            input_vector_text = row[1].lower()
            input_vector_num = [input_vector_text.count(char) for char in alphabet]


            # normalize it using Euclidean normalization v/|v|
            normalization = np.linalg.norm(input_vector_num)
            input_vector_y = list(input_vector_num / normalization)

            data.append([extectdOutput, input_vector_y])
    return data




def main():

    train_data = readFile("lang.train.csv")
    provideLearning(train_data, 1, 100)


    if input("print yes/no to test lang.test.csv:     ") == "yes":
        test_data = readFile("lang.test.csv")
        provideTesting(test_data)



if __name__ == "__main__":
    main()