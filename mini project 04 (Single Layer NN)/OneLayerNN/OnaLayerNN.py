import csv
import math
from random import random


def readFile(fileName):
    data = []
    with open(fileName, 'r', encoding="UTF-8") as file:
        reader = csv.reader(file)
        for case in reader:
            data.append([case[0], case[1]])
    return data




class Perceptron:
    def __init__(self):
        self.weights = None
        self.bias = None
        self.learningRate = None

    def printWeightsBiases(self):
        print(self.bias, self.weights)

    def initWeightBias(self, numOfWeights):
        self.weights = [random() for i in range(numOfWeights)]
        self.bias = random()

    def initLearningRate(self, learningRate):
        self.learningRate = learningRate

    def dotProduct(self, inputVector):
        dotProductRes = []
        for i in range(len(inputVector)):
            dotProductRes.append(self.weights[i] * inputVector[i])
        # print("dot product of: ", dotProductRes)
        return dotProductRes

    def stepFunction(self, net):
        if net >= 0: return 1
        else: return 0

    def calculateNet(self, inputVector):
        sum1 = sum(self.dotProduct(inputVector))
        # print("sum is ", sum1)
        # print("sum - bias is ", sum1 - self.bias)
        return sum1 - self.bias

    def calculateOutputY(self, inputVector):
        return self.stepFunction(self.calculateNet(inputVector))

    def updateValues(self,expectedOutPutD, outputY, inputVector):
        self.updateBias(expectedOutPutD, outputY)
        self.updateWeights(expectedOutPutD, outputY, inputVector)

    def updateWeights(self, expectedOutPutD, outputY, inputVector):
        scalar = self.learningRate * (expectedOutPutD - outputY)
        scalarInputVector = [scalar * value for value in inputVector]
        updatedWeights = [x + y for x,y in zip(self.weights, scalarInputVector)]
        # print("updated weights: ", updatedWeights)
        self.weights= updatedWeights

    def updateBias(self, expectedOutPutD, outputY):
        updatedBias = self.bias - (self.learningRate * (expectedOutPutD - outputY))
        self.bias = updatedBias


class PerceptroneTrainTest:
    allPossibleTrainingCases = []
    allPerceptrones = []
    correctAnswears = 0

    def countLettersInText(self, text):
        inputVector = [0] * 26
        alphabet = 'abcdefghijklmnopqrstuvwxyz'
        for i in range(26):
            inputVector[i] = text.count(alphabet[i])
        return inputVector

    def euclidieanNormalization(self, vector):
        squareValueSum = 0
        for i in range(26):
            squareValueSum += vector[i] ** 2
        euclideanNormV = math.sqrt(squareValueSum)
        return [x / euclideanNormV for x in vector]

    def moidfySet(self, data):
        modifiedData = list()

        allTrainingCases = set()
        for case in data:
            allTrainingCases.add(case[0])
        allTrainingCases = sorted(list(allTrainingCases))
        PerceptroneTrainTest.allPossibleTrainingCases = allTrainingCases
        lengthAllTrainingCases = len(PerceptroneTrainTest.allPossibleTrainingCases)


        for case in data:

            # ---------------------------------------------forming the expectedOutput vector
            expectedOutput = [0] * lengthAllTrainingCases
            for i in range(lengthAllTrainingCases):
                if (allTrainingCases[i] == case[0]):
                    expectedOutput[i] = 1
                    break
            # ----------------------------------------------

            # --------------------------------counting down letters in text
            inputVector = PerceptroneTrainTest.countLettersInText(case[1])
            # -----------------------------------

            modifiedData.append([expectedOutput, inputVector])

        # ------------------------------------- Euclidean normalization
        for case in modifiedData:
            case[1] = PerceptroneTrainTest.euclidieanNormalization(case[1])
        # ----------------------------------------

        return modifiedData

    def trainMyNN(self, trainingSet, learningRate, itterations):

        modifiedTrainingSet = PerceptroneTrainTest.moidfySet(trainingSet)

        print("\n", "=" * 90, "\n START TEACHING, PLEASE WAIT\n", "=" * 90)

        # print("=" * 65)                                         # ============= delete
        # print("modified training set is: ")                     # ============= delete
        # for case in modifiedTrainingSet:                                # ============= delete
        #     print(case)                                         # ============= delete
        # print("="*65)                                           # ============= delete

        numOfWeights = len(modifiedTrainingSet[0][1])
        numOfPerceptrones = len(modifiedTrainingSet[0][0])

        perceptornes = [Perceptron() for _ in range(numOfPerceptrones)]
        PerceptroneTrainTest.allPerceptrones = perceptornes

        for perceptrone in perceptornes:
            perceptrone.initWeightBias(numOfWeights)
            perceptrone.initLearningRate(learningRate)

        # print("=" * 65, "generated bias adn weights: ")  # ============= delete
        # for obj in perceptornes:
        #     obj.printWeightsBiases()
        # print("=" * 65)  # ============= delete

        for k in range(itterations):

            if(k%10 == 0):
                progress = int(k / itterations * 100)
                print(f"\r          {progress}%", end='', flush=True)

            for j in range(len(modifiedTrainingSet)):
                # print("itter number is: ", k + 1, "       |       ", "case number is: ", j + 1)
                for i in range(len(perceptornes)):
                    inputVector = modifiedTrainingSet[j][1]
                    outputY = perceptornes[i].calculateOutputY(inputVector)
                    expectedOutPutD = modifiedTrainingSet[j][0][i]
                    # print("perceptoron: ", i + 1,"    |   d = " , expectedOutPutD," |   y= " , outputY)
                    if outputY != expectedOutPutD:
                        perceptornes[i].updateValues(expectedOutPutD, outputY, inputVector)

        print("\r          100%", end='', flush=True)
        print("\n", "=" * 90, "\n TEACHING FINISHED SUCCESFULLY\n", "=" * 90)

    def translateResult(self, vector):
        result = []
        for i in range(len(vector)):
            if(vector[i] == 1):
                result.append(PerceptroneTrainTest.allPossibleTrainingCases[i])
        return result

    def countAccuracy(self, expectedOutputVector, outputVector):
        if(expectedOutputVector == outputVector): PerceptroneTrainTest.correctAnswears += 1

    def showAccuraccy(self, numberOfCases):
        print("="*90, "\n ACCURACY OF TESTING SET IS: ",  PerceptroneTrainTest.correctAnswears / numberOfCases * 100, "\n", "="*90)

    def testMyNN(self, testSet):
        print("="*90, "\n START OF TESTING", "\n", "="*90)
        modifiedTestSet = PerceptroneTrainTest.moidfySet(testSet)

        j=0
        for case in modifiedTestSet:
            inputVector = case[1]
            expectedOutputVector = case[0]
            outputVector = []
            j += 1
            for i in range(len(PerceptroneTrainTest.allPerceptrones)):
                outputVector.append(PerceptroneTrainTest.allPerceptrones[i].calculateOutputY(inputVector))
            print("case number: ", j, "    |  Expected output: ", PerceptroneTrainTest.translateResult(expectedOutputVector), "   Predicted output is: ", PerceptroneTrainTest.translateResult(outputVector))
            PerceptroneTrainTest.countAccuracy(expectedOutputVector, outputVector)

        PerceptroneTrainTest.showAccuraccy(len((testSet)))

    def giveResultOf(self, text):
        inputVector = PerceptroneTrainTest.euclidieanNormalization(PerceptroneTrainTest.countLettersInText(text))
        outputY = []
        for perceptron in PerceptroneTrainTest.allPerceptrones:
            outputY.append(perceptron.calculateOutputY(inputVector))
        # print(outputY)
        result = PerceptroneTrainTest.translateResult(outputY)
        print(result)

# ===============================================================================================
PerceptroneTrainTest = PerceptroneTrainTest()

trainingSet = readFile("lang.train.csv")
PerceptroneTrainTest.trainMyNN(trainingSet, 0.01122, 2000)


printTest = input("\n\n print to the console if to test by test file: (y/n)")
if (printTest == 'y'):
    testingSet = readFile('lang.test.csv')
    PerceptroneTrainTest.testMyNN(testingSet)

while True:
    testText = input("print text to identify language (print 0 to exit): ")
    if testText == '0':
        break
    PerceptroneTrainTest.giveResultOf(testText)


