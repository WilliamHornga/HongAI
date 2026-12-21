import numpy as np
import time
import matplotlib.pyplot as plt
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
        self.dataset = {'train': {'input': None,
                                  'ground_truth': None},
                        'val': {'input': None,
                                  'ground_truth': None}
                                  
                                  }
        self.training_history = {'train': [],
                                 'val': []}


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

        # If training from random weights as starting point
        else:
            # Adding random init weights and biases to all layers except last one
            for i in range(len(self.layers)-1):
                # Initialize weights and gradients
                self.layers[i].weights = np.random.rand(self.layers[i+1].size, self.layers[i].size)
                self.layers[i].dL_dW = np.zeros([self.layers[i+1].size, self.layers[i].size])

                # Initialize bias and gradients
                self.layers[i].bias = np.random.rand(self.layers[i+1].size, 1)
                self.layers[i].dL_db = np.zeros([self.layers[i+1].size, 1])


    def supervisedTraining(self, training_dataset, val_dataset, epochs, scaling=1):
        batch_size=10
        NN.read_dataset(training_dataset, val_dataset, scaling)

        batch_idx = np.random.randint(len(self.dataset['train']['ground_truth']), size=batch_size)

        for i in range(epochs):
            if epochs % 100 == 0:
                save_history = True
                self.training_history['train'].append(0)

            for idx in batch_idx:
                eachinput = self.dataset['train']['input'][idx]
                ground_truth = self.dataset['train']['ground_truth'][idx]

                # Feed forward
                result = self.feedForward(eachinput)

                if save_history:
                    self.training_history['train'][-1] += np.abs(result-ground_truth)

                # Back propagation
                self.backwardPropagation(ground_truth)

            if save_history:
                self.validation()
                save_history = False

            # Update weights
            self.update_weights()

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

            
    def read_dataset(self,train_dataset, val_dataset, scaling):
        train_data = np.loadtxt(train_dataset, delimiter=",", skiprows=1)
        val_data = np.loadtxt(val_dataset, delimiter=",", skiprows=1)

        input_size = self.layers[0].size

        # Train dataset
        self.dataset['train']['input'] = (train_data[:, :input_size])[..., np.newaxis] * scaling
        self.dataset['train']['ground_truth'] = train_data[:, input_size:] * scaling

        # Val dataset
        self.dataset['val']['input'] = (val_data[:, :input_size])[..., np.newaxis] * scaling 
        self.dataset['val']['ground_truth'] = val_data[:, input_size:] * scaling
 

    def validation(self):
        rms = 0
        for i in range(len(self.dataset['val']['ground_truth'])):
            ans = self.feedForward(self.dataset['val']['input'][i])
            error = ans-self.dataset['val']['ground_truth'][i]
            rms += error*error
        rms = np.sqrt(rms/float(len(self.dataset['val']['ground_truth']))/(self.scaling*self.scaling))

        self.training_history['val'].append(rms)

        print(f"Validation error: {rms}")
        
    def evaluate(self):
        # Display loss over training
        print('RMS Validation', self.training_history['train'])

        train_error = np.array(self.training_history['train']).ravel()  # shape: (13,)
        val_error = np.array(self.training_history['val']).reshape(-1)

        plt.figure(figsize=(8, 4))
        plt.plot(train_error, marker="o")
        plt.plot(val_error, marker="x")
        plt.title("Validation Error Over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Error")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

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
                if self.layers[i].activation.lower() == 'relu':
                    # Loss relative output before activation function
                    self.layers[i].dL_dx =  self.layers[i].dL_da * self.derivative_relu(self.layers[i].x.T)

                    # Gradient loss relative weights
                    self.layers[i-1].dL_dW += self.layers[i].dL_dx.T @ self.layers[i-1].a.T * self.batchsizefactor

                    # Gradient loss relative bias
                    self.layers[i-1].dL_db += self.layers[i].dL_dx.T * self.batchsizefactor

                    if self.layers[i-1].layertype.lower() == 'input':
                        break

                    # Gradient loss relative previous layer output
                    self.layers[i-1].dL_da = self.layers[i].dL_dx @ self.layers[i-1].weights
 

    def derivative_relu(self,input):
        output = np.maximum(input, 0)
        output = np.where(output > 0, 1, 0)

        return output

    def update_weights(self):
        counter = 3
        for layer in self.layers[:-1]:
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
        self.dL_dW = np.zeros([np.size(self.dL_dW,axis=0), np.size(self.dL_dW,axis=1)])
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


    NN.initNetwork('final_weights.json')
    NN.initNetwork()

    train_dataset = 'training_data.csv'
    val_dataset = 'validation_data.csv'
    epochs = 5000

    
    NN.supervisedTraining(train_dataset, val_dataset, epochs, scaling=0.01)
    NN.evaluate()
    NN.saveWeights()
    print('11+11',NN.predict(np.array([[11],[11]])))
    print('50+79',NN.feedForward(np.array([[50],[79]])))
   