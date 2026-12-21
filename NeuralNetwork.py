import numpy as np
import time
import matplotlib as plt
import json

class HongAI():
    def __init__(self):
        self.layers = []
        self.learning_rate = 0.01
        self.improvements = []
        self.batchsize = 4
        self.batchsizefactor = 1 / self.batchsize
        self.input = None
        self.output = None
        self.scaling = 1


    def addLayer(self, layersize, layertype='Hidden', activation=None):
        if layertype.lower() == 'input':
            self.layers.append(Layer(layer_size=layersize, activation=activation, layer_type=layertype))

        elif layertype.lower() == 'hidden':
            self.layers.append(Layer(layer_size=layersize, activation=activation))

        elif layertype.lower() == 'output':
            self.layers.append(OutputLayer(layer_size=layersize, lossfunction='RMS'))


    def initNetwork(self, pretrained_weigts=None):

        if pretrained_weigts:
            with open(pretrained_weigts, 'r', encoding="utf-8") as file:
                pretrained_weights = json.load(file)
                print(pretrained_weights)

                print('len', len(self.layers))
                for i in range(len(self.layers[:-1])):
                    self.layers[i].weights = np.array(pretrained_weights['layer']['weights'][i])
                    self.layers[i].bias = np.array(pretrained_weights['layer']['bias'][i])
                    print(i)

                self.scaling = pretrained_weights['scaling']


                print(self.layers[1].weights)
        else:
            # Adding random init weights and biases to all layers except last one
            for i in range(len(self.layers)-1):
                # Initialize weights and gradients
                self.layers[i].weights = np.random.rand(self.layers[i+1].size, self.layers[i].size)
                self.layers[i].dL_dW = np.zeros([self.layers[i+1].size, self.layers[i].size])

                # Initialize bias and gradients
                self.layers[i].bias = np.random.rand(self.layers[i+1].size, 1)
                self.layers[i].dL_db = np.zeros([self.layers[i+1].size, 1])


    def supervisedTraining(self, dataset, epochs, scaling=1):
        batch_size=10
        batch_idx = np.random.randint(len(self.ground_truth), size=batch_size)

        if int(scaling) != int(1):
            self.scaling = scaling
            self.input = self.input*self.scaling
            self.ground_truth = self.ground_truth * self.scaling

        for i in range(epochs):
            for idx in batch_idx:
                eachinput = self.input[idx]
                ground_truth = self.ground_truth[idx]

                # Feed forward
                result = self.feedForward(eachinput)

                # Back propagation
                self.backwardPropagation(ground_truth)

            # Update weights
            self.update_weights()

            self.validation(None)

            for layer in self.layers:
                layer.resetGradient()

    def saveWeights(self, filename = 'final_weights.json'):
        network = {"scaling": 0.01,
                    "layer": 
                   {"weights": [],
                    "bias": []}
                    
        }

        for layer in self.layers:
            if layer.layertype.lower() != 'output':
                network['layer']['weights'].append(layer.weights.tolist())
                network['layer']['bias'].append(layer.bias.tolist())

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(network, f, indent=2)
        print('weights',  network['layer']['weights'])

            
    def read_dataset(self,dataset):
        data = np.loadtxt(dataset, delimiter=",", skiprows=1)
        input_size = self.layers[0].size
        
        self.input = (data[:, :input_size])[..., np.newaxis]  
        self.ground_truth = data[:, input_size:] 


    def validation(self, dataset):
        ground_truth = np.array([12])
        eachinput = np.array([[11],[1]])

        ans = self.feedForward(eachinput)

        self.improvements.append(ans-ground_truth)

        print(f"Valifation error: {ans-ground_truth}")
        
    def evaluate(self):
        # Display loss over training
        pass

    def feedForward(self, x):
        counter = 0
        a = x
        for layer in self.layers:

            a, x = layer.eachFeedForward(a, x)
            counter += 1
            
        return x

    def predict(self, input):
        input = input*self.scaling
        output = self.feedForward(input)/self.scaling
        return output


    def backwardPropagation(self, ground_truth):
        
        for i in range(len(self.layers) - 1, -1, -1):
            if self.layers[i].layertype.lower() == 'output':
                # Gradient loss relative output
                self.layers[i].dL_dx = self.layers[i].a - ground_truth

                # Gradient loss relative weights
                self.layers[i-1].dL_dW += self.layers[i].dL_dx @ self.layers[i-1].a.T * self.batchsizefactor
    
                # Gradient loss relative bias
                self.layers[i-1].dL_db += self.layers[i].dL_dx * self.batchsizefactor

                # Gradient loss relative previous layer output
                self.layers[i-1].dL_da = self.layers[i].dL_dx @ self.layers[i-1].weights

                
            else:
                #print(self.layers[i].layertype.lower())
                if self.layers[i].activation.lower() == 'relu':
                    # Loss relative output before activation function
                    self.layers[i].dL_dx =  self.layers[i].dL_da * self.derivative_relu(self.layers[i].x.T)

                    # Gradient loss relative weights
                    #self.layers[i-1].dL_dW = self.layers[i].dL_dx.T @ self.layers[i-1].a.T
                    self.layers[i-1].dL_dW += self.layers[i].dL_dx.T @ self.layers[i-1].a.T * self.batchsizefactor
                    #print('dLdW', self.layers[i-1].dL_dW)
                    print('dLdW hidden', self.layers[i-1].dL_dW)
                    print('add',self.layers[i].dL_dx.T @ self.layers[i-1].a.T)
                    print(f"firstvalue {self.layers[i-1].dL_dW[0,0]}")

                    # Gradient loss relative bias
                    #self.layers[i-1].dL_db = self.layers[i].dL_dx.T
                    self.layers[i-1].dL_db += self.layers[i].dL_dx.T * self.batchsizefactor

                    if self.layers[i-1].layertype.lower() == 'input':
                        #print('input')
                        break

                    self.layers[i-1].dL_da = self.layers[i].dL_dx @ self.layers[i-1].weights
 

    def derivative_relu(self,input):
        output = np.maximum(input, 0)
        output = np.where(output > 0, 1, 0)

        return output

    def update_weights(self):
        counter = 3
        for layer in self.layers[:-1]:
            pass
            '''
            print(':________________', counter)
            print('derivative weights', np.shape(layer.dL_dW))
            print('weights',np.shape(layer.weights))
            print('db', np.shape(layer.dL_db))
            '''
            layer.weights -= self.learning_rate * layer.dL_dW
            layer.bias -= self.learning_rate * layer.dL_db

            counter -= 1


class Layer():
    def __init__(self, layer_size, activation=None, layer_type='hidden'):
        self.size = layer_size
        self.weights = None
        self.bias = None
        self.activation = activation
        self.layertype = layer_type 
        self.a = None
        self.x = None

        self.dL_dx = None
        self.dL_da = None

        self.dL_dW = None
        self.dL_db = None

    def resetGradient(self):
        # Reset the gradients for weights and bias
        #print('size',self.dL_dW.size)
        self.dL_dW = np.zeros([np.size(self.dL_dW,axis=0), np.size(self.dL_dW,axis=1)])
        #print('hej',self.dL_dW)
        self.dL_db = np.zeros([np.size(self.dL_db,axis=0), np.size(self.dL_db,axis=1)])


    def eachFeedForward(self, a, x):
        self.a = a
        self.x = x

        x_nplus1 = np.matmul(self.weights, self.a) + self.bias
        
        if self.activation.lower() == 'relu':
            a_nplus1 = self.relu(x_nplus1)
        else:
            a_nplus1 = x_nplus1

        return a_nplus1, x_nplus1

    def relu(self, x):
        a = np.maximum(0, x)
        return a

    def derivative_relu(self,input):
        output = np.maximum(input, 0)
        output = np.where(output > 0, 1, 0)

        return output

    def __str__(self):
        return 'Hidden Layer'



class OutputLayer():
    def __init__(self, layer_size, lossfunction):
        self.size = layer_size
        self.lossfunction = lossfunction
        self.layertype = 'output'
        self.a = None
        self.x = None

    def resetGradient(self):
        pass

    def eachBackPropagation(self, input):
        # Input is the predition minus ground truth

        pass

    def eachFeedForward(self, a, x):
        self.a = a
        self.x = x
        return a, x

    def __str__(self):
        return 'Output Layer'

if __name__ == "__main__":
    
    NN = HongAI()
    NN.addLayer(2, 'input', 'relu')
    NN.addLayer(4, 'hidden', 'relu')
    NN.addLayer(5, 'hidden', 'relu')
    NN.addLayer(1, 'output')




    dataset = 'testdata.csv'
    epochs = 1000

    NN.read_dataset(dataset)
    NN.supervisedTraining(dataset, epochs, scaling=0.01)
    NN.evaluate()
    NN.saveWeights()
    print('11+11',NN.predict(np.array([[11],[11]])))
    print('50+79',NN.feedForward(np.array([[50],[79]])))


    NN.initNetwork('final_weights.json')
    #NN.initNetwork()
    print('11+11',NN.predict(np.array([[11],[11]])))
   