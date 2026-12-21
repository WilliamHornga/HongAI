import numpy as np
from NeuralNetwork import HongAI



def main():
    
        NN = HongAI()
        NN.addLayer(2, 'input', 'relu')
        NN.addLayer(4, 'hidden', 'relu')
        NN.addLayer(5, 'hidden', 'relu')
        NN.addLayer(1, 'output')
    
        NN.initNetwork()
    
        dataset = 'testdata.csv'
        epochs = 1000
    
        NN.read_dataset(dataset)
        NN.supervisedTraining(dataset, epochs, scaling=0.01)
        NN.evaluate()
        NN.saveWeights()
        print('11+11',NN.predict(np.array([[11],[11]])))
       


if __name__ == '__main__':
    main()



