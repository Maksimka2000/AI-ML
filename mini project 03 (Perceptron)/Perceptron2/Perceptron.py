import csv
from random import random



class Perceptron:
    def __init__ (self):
        self.learningRate = 0
        self.iterations = 0
        self.weights = []
        self.bias = None
        self.error = 0

    def initWeights(self, numOfWeight):
        for i in range(numOfWeight):
            self.weights.append(random())
        self.bias = random()
        print("generated weigts are: ", self.weights)
        print("generated bias is: ", self.bias)

    def calculateNet(self, vectors):
        net = sum(self.dotProduct(self.weights, vectors)) - self.bias
        # print("result of net is: ", net)
        return net

    def calculateOutput(self, vectors):
        return self.stepFunciton(self.calculateNet(vectors))

    def stepFunciton(self, net):
        if net > 0: return 1
        else: return 0

    def dotProduct(self, w, x):
        result = []
        for i in range(len(w)):
            result.append(w[i]*x[i])
        return result

    def oneValueDotProduct(self, value, vector):
        return [value * x for x in vector]

    def sumVectors(self, v1, v2):
        result = []
        for i in range(len(v1)):
            result.append(v1[i] + v2[i])
        return result

    # -------------------------------------------------------------
    # def updateValues(self, expectedOutput, inputVector, output):
    #     if expectedOutput != output:
    #         self.updateWeight(expectedOutput, inputVector, output)
    #         self.updateBias(expectedOutput, output)
    #         self.calsulateIteratioinError(expectedOutput, output)
    # -------------------------------------------------------------

    def updateWeight(self, expectedOutput, inputVector, output):
        updatedWeight = self.sumVectors(self.weights, self.oneValueDotProduct(self.learningRate * (expectedOutput - output), inputVector))
        self.weights = updatedWeight
        print("updated weights are: ", updatedWeight)

    def updateBias(self, expectedOutput, output):
        updateBias = self.bias - (self.learningRate * (expectedOutput - output))
        self.bias = updateBias
        print("updated bias is", updateBias)

    def calsulateIteratioinError(self, extectedOutput, output):
        self.error = self.error + (extectedOutput - output)**2

    def trainPerceptron(self, data, learningRate, iterations):

        self.learningRate = learningRate
        self.iterations = iterations

        print("="*60, "initialization of weights and bias")
        self.initWeights(len(data[0][0]))
        print("="*60, "\n")

        print("="*60, "updating the weights and biases")
        for i in range(self.iterations):
            self.error = 0
            print("-" * 60, " itteration num is: ", i+1)
            for j in range(len(data)):
                expecteOutput = translateResultIverse(data[j][1])
                inputVector = data[j][0]
                output = self.calculateOutput(inputVector)
                # -------------------------------------------------------------
                # print("-"*60) //
                # print("itteration: ", i+1, "    |  case number is: ", j+1)
                # print("expected output: ", expecteOutput, " |  real output: ", output)
                # self.updateValues(expecteOutput, inputVector, output)
                # print("-" * 60)
                # ------------------------------------------------------------- = updateValues(expecteOutput, inputVector, output) =>
                if expecteOutput != output:
                    print("itteration: ", i + 1, "      |  case number is: ", j + 1)
                    print("expected output: ", expecteOutput, " |  real output: ", output)
                    self.updateWeight(expecteOutput, inputVector, output)
                    self.updateBias(expecteOutput, output)
                    self.calsulateIteratioinError(expecteOutput, output)
                    print('\n')
                #
                # -------------------------------------------------------------
            self.printError(len(data))
            print("-" * 60, "\n")
        print("=" * 60, "\n")

    def printError(self, n):
        print("="*60 )
        print("iteration error is: ", (self.error / n) * 100, "%" )
        print("="*60, "")


def readDataFromFile(fileName):
    data = []
    with open(fileName, 'r') as file:
        reader = csv.reader(file, delimiter=',')
        for row in reader:
            addVectors = [float(i) for i in row[:4]]
            addExpectedOutput = row[-1]
            data.append([addVectors, addExpectedOutput])
    # print("="*60 ,"your loaded data is: \n", data)
    # print("="*60, "\n")
    return data

def translateResult(res):
    if res == 1: result = "Iris-versicolor"
    else: result = "Iris-virginica"
    return result

def translateResultIverse(res):
    if res == "Iris-versicolor": result = 1
    else: result = 0
    return  result

def clasifyData(data):
    counter = 0
    print("=" * 60, "classifing your provided data", "\n\nprovided data: ", data, "\n")
    for i in range(len(data)):
        vector = data[i][0]
        extectedValue = data[i][1]
        print("case number: ", i+1)
        result = perceptron.calculateOutput(vector)
        print("expected result is: ", extectedValue, " |  Outputed result is: ", translateResult(result), '\n')
        if(extectedValue == translateResult(result)):
            counter += 1
    print("accuracy: ", len(data), "/", counter)
    print("="*60)



# =======================================================


data = readDataFromFile('perceptron.data')
testData = readDataFromFile('perceptron.test.data')

perceptron = Perceptron()
perceptron.trainPerceptron(data, 0.01, 300)

clasifyData(testData)




