import numpy as np

class HongAI():
    def __init__(self):
        self.layers = []

        print('hej')

    def addLayer(self, layersize):
        self.layers.append(Layer(layer_size=layersize))


    def initNetwork(self, pretrained_weigts=None):

        if pretrained_weigts:
            # Add pretrained weights to the network
            pass

        # Adding random init weights and biases to all layers except last one
        for i in range(len(self.layers)-1):
            print(self.layers[i].size)
            self.layers[i].weights = np.random.rand(self.layers[i+1].size, self.layers[i].size)
            print(self.layers[i].weights)

            self.layers[i].bias = np.random.rand(1, self.layers[i].size)


    def train(self):
        pass

    def feedForward(self, x):

        for layer in self.layers:
            x = layer.eachFeedForward(x)

        print(x)
        return x

    def backwardPropagation(self):
        pass

class Layer():
    def __init__(self, layer_size, activation=None):
        self.size = layer_size
        self.weights = None
        self.bias = None

    def eachFeedForward(self, x):
        output = self.weights * x + self.bias
        return output
        
    

if __name__ == "__main__":
    NN = HongAI()
    NN.addLayer(5)
    NN.addLayer(4)
    NN.addLayer(5)
    NN.addLayer(4)
    NN.initNetwork()

    input = np.array([1,2,3,4,1])

    print(input)
    print(input.T)

    #NN.feedForward(input)
    #print(NN.layers)