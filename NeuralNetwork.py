import numpy as np

class HongAI():
    def __init__(self):
        self.layers = []
        self.learning_rate = 0.2


    def addLayer(self, layersize, layertype='Hidden', activation=None):
        if layertype.lower() == 'input':
            self.layers.append(Layer(layer_size=layersize, activation=activation, layer_type=layertype))

        elif layertype.lower() == 'hidden':
            self.layers.append(Layer(layer_size=layersize, activation=activation))

        elif layertype == 'Output' or 'output':
            self.layers.append(OutputLayer(layer_size=layersize, lossfunction='RMS'))


    def initNetwork(self, pretrained_weigts=None):

        if pretrained_weigts:
            # Add pretrained weights to the network
            pass

        # Adding random init weights and biases to all layers except last one
        for i in range(len(self.layers)-1):
            print(self.layers[i].size)
            
            self.layers[i].weights = np.random.rand(self.layers[i+1].size, self.layers[i].size)
            print('weightsize',np.shape(self.layers[i].weights))
            #print(self.layers[i].weights)

            self.layers[i].bias = np.random.rand(self.layers[i+1].size, 1)

    def train(self, dataset):

        with open('testdata.csv') as dataset:
            #print(dataset.read())
            rawdata = dataset.read().split('\n')
            input = []
            ans = []
            for line in rawdata:
                if line:
                    splitline = line.split(',')
                    input.append([float(splitline[0]), float(splitline[1])])
                    #b.append(splitline[1])
                    ans.append(float(splitline[2]))
            input = np.array(input)
            ans = np.array(ans)


        for i in range(20):#len(ans)):
            #ground_truth = ans[i]
            #eachinput = input[i].T
            #print('groundtruth from dataset', ground_truth)
            #print('input from dataset', eachinput)
            ground_truth = np.array([12])
            eachinput = np.array([[11],[1]])
            print('truth', ground_truth)
            print('theinput', eachinput)
            result = self.feedForward(eachinput)

            for layer in self.layers:
                print('x for each layer', layer.a)

            self.backwardPropagation(ground_truth)

            self.update_weights()

            print('result after each backprop', result)

    def feedForward(self, x):
        counter = 0
        a = x
        for layer in self.layers:
            print('layer', counter)
            print('____________________________')
            #print('each x in feedforward', x)
            #print('each weight', layer.weights)
            #print('each bias', layer.bias)
            print(layer)
            a, x = layer.eachFeedForward(a, x)

            print('new a',a)
            counter += 1
            

        return x

    def backwardPropagation(self, ground_truth):
        print('layers backprop', self.layers)

        for i in range(len(self.layers) - 1, -1, -1):
            print('Layer', i)
            print('_________________________________')
            if self.layers[i].layertype.lower() == 'output':
                print(self.layers[i].layertype.lower())
                print('last a output', self.layers[i].a)
                self.layers[i].dL_dx = self.layers[i].a - ground_truth

                #print('last a - 1', self.layers[i-1].a)

                print('dL_dx shape output', np.shape(self.layers[i].dL_dx))
                print('a from last hdden layer', np.shape(self.layers[i-1].a.T))

                # added @
                self.layers[i-1].dL_dW = self.layers[i].dL_dx @ self.layers[i-1].a.T
                print('dLdW output', np.shape(self.layers[i-1].dL_dW))


                #print(' dL_dx',np.shape(self.layers[i].dL_dx))
                #print(np.shape(self.layers[i-1].a))


                #print(self.layers[i-1].dL_dW)
                self.layers[i-1].dL_db = self.layers[i].dL_dx

                #print('dldb',self.layers[i-1].dL_db)

                #Added multiplcation with weights
                print('weights in second last layer', np.shape(self.layers[i-1].weights))
                self.layers[i-1].dL_da = self.layers[i].dL_dx @ self.layers[i-1].weights

                print('first dlda',np.shape(self.layers[i-1].dL_da))

                
            else:
                print(self.layers[i].layertype.lower())
                if self.layers[i].activation.lower() == 'relu':


                    # Gradient Loss relative x
                    print('______Gradient Loss Relative X______')
                    print('dLda shape', np.shape(self.layers[i].dL_da))
                    print('drelu_dx', np.shape(self.derivative_relu(self.layers[i].a)))
                    print('dLda ', self.layers[i].dL_da)
                    print('drelu_dx', self.derivative_relu(self.layers[i].a.T))
                    self.layers[i].dL_dx =  self.layers[i].dL_da * self.derivative_relu(self.layers[i].a.T)

                    print('dL/dx', self.layers[i].dL_dx)

                    # Gradient loss relative weight
                    print('______Gradient Loss Relative Weight______')
                    print('dLdx shape', np.shape(self.layers[i].dL_dx))
                    print('a_n-1', np.shape(self.layers[i-1].a))

                    self.layers[i-1].dL_dW = self.layers[i].dL_dx.T @ self.layers[i-1].a.T
                    #self.layers[i-1].dL_dW = self.layers[i].T @ self.layers[i-1].a.T
                    print('dLdW hidden', np.shape(self.layers[i-1].dL_dW))

                    # Gradient loss relative bias
                    print('______Gradient Loss Relative Weight______')
                    print('dLdx shape', np.shape(self.layers[i].dL_dx.T))
                    self.layers[i-1].dL_db = self.layers[i].dL_dx.T

                    if self.layers[i-1].layertype.lower() == 'input':
                        print('input')
                        break

                    print('______Gradient Loss Relative previous a______')
                    print('dLda shape', np.shape(self.layers[i-1].weights.T))
                    print('derivative relu ', np.shape(self.layers[i-1].weights.T))
                    self.layers[i-1].dL_da = self.layers[i].dL_dx @ self.layers[i-1].weights
                    print('next dlda', self.layers[i-1].dL_da)

                #print('dLdx', np.shape(self.layers[i].dL_dx))
                #print('dLda', np.shape(self.layers[i].dL_da))
                #print('dLdW', np.shape(self.layers[i].dL_dW))

            #if self.layers[i].dL_dW:
            #    
 

           
            #self.layers[i-1].dL_dW = 0
            #layer.eachBackPropagation(input)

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


    NN.initNetwork()
    #input = np.array([[11],[1]])
    
    #output = NN.feedForward(input)


    NN.train(None)

    '''
    

    #print(input)
    #print(input.T)
    

    output = np.maximum(input, 0)
    print(output)
    output = np.where(output > 0, 1, 0)
    print(output)
    '''
    #NN.feedForward(input)
    #print(NN.layers)