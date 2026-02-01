#generic neural network class 
import numpy as np
SEED = 42
np.random.seed(SEED)

class myRegressor:
    
    def __init__(self, input_dim, hidden_layers_list, activation, learning_rate, batch_size):
        self.input_dim = input_dim
        self.activation = activation
        self.lr = float(learning_rate)
        self.batch_size = int(batch_size)
        self.hidden_layers_list = hidden_layers_list
        self.weights = []
        self.init_weights(self.hidden_layers_list) # initializes weights, and grad accumulator array
       

        


    def init_weights(self, layers_list):
        n = len(layers_list) #n is number of layers, n+1 is number of weights matrices
        self.grad_accumulator = [] #list of accumulated gradient matrices
        for i in range(n+1):            
            if i == 0:
                wi = np.zeros((layers_list[i], self.input_dim + 1))
            
            elif i == n:
                wi = np.zeros((1, layers_list[i-1] + 1))

            else:
                wi = np.zeros((layers_list[i], layers_list[i-1] + 1))

            self.weights.append(wi)
            self.grad_accumulator.append(np.zeros_like(wi))
    


    def relu(self, x):
        #x is a scalar or a numpy array, applies element wise
        return np.maximum(0,x)
    
    def relu_grad(self, x):
        #x is a scalar or a numpy array, applies element wise
        return (x > 0).astype(float)

    def sigmoid(self, x):
        #x is a scalar or a numpy array, applies element wise
        return 1/(1 + np.exp(-x))
    
    def sigmoid_grad(self, x):
        #x is a scalar or a numpy array, applies element wise
        s = self.sigmoid(x)
        return s * (1 - s)
    

    def zero_grad(self):
        for i in range(len(self.grad_accumulator)):
            self.grad_accumulator[i].fill(0.0)



    def backprop(self, input, target):
        #target is a scalar 
        #input is a vector of shape (input_dim, 1)
        #forward pass         
        pre_activations  = [input] #list of a_j 
        post_activations = [input] #list of z_j

        n = len(self.hidden_layers_list)


        for i in range(n+1):
            z_prev = np.vstack([np.array([[1]]), post_activations[i] ])
            a = self.weights[i] @ z_prev
            pre_activations.append(a)

            # z = activation on a for hidden layers, z = a, for output layer
            if (i != n and self.activation == 'relu'):
                z = self.relu(a)
                post_activations.append(z)

            if (i != n and self.activation == 'sigmoid'):
                z = self.sigmoid(a)
                post_activations.append(z)

            if (i == n):
                z = a
                post_activations.append(z)

        #output units or last layer del computations
        #in reverse order 
        delta = []
        gradients = [] # list of gradient matrices 
        
        #for output layer, no activation function 
        y = post_activations[-1][0][0] #predicted output
        del_output = np.array([[y - target]]) #(np.array of shape (1,1))
        delta.append(del_output)
        loss = 0.5 * (y - target)**2 #mse loss 
        
        #for hidden layers, with activation function
        for i in range(n, 0, -1):

            del_prev = delta[-1]
            w = self.weights[i][:, 1:]
            del_temp = (w.T @ del_prev) 
            
            if(self.activation == 'relu'):
                grad_activation_a = self.relu_grad(pre_activations[i])
            
            if(self.activation == 'sigmoid'):
                grad_activation_a = self.sigmoid_grad(pre_activations[i])
            
            del_current = del_temp * grad_activation_a
            delta.append(del_current)

            
        delta.reverse() #delta[0] is for 1st hideen layer, delta[1] is for 2nd hidden layer etc..

        #gradient computation
        for i in range(n+1):
            z_i = np.vstack([np.array([[1]]), post_activations[i] ])
            grad_i = delta[i] @ z_i.T
            gradients.append(grad_i)

        return gradients, loss


    def batch_backprop(self, X_batch, y_batch):
        #excpects X_batch to be of shape (batch_size, input_dim)
        #expects y_batch to be of shape (batch_size,)

        total_loss = 0.0 
        self.batch_loss = 0.0  # zero out the loss 
        self.zero_grad() #zero out the grad accumulator

        B = X_batch.shape[0]
        for i in range(B):
            x_sample = X_batch[i].reshape(-1,1) #shape (input_dim, 1)
            y_sample = y_batch[i]
            grads, loss = self.backprop(x_sample, y_sample)
            total_loss += loss
            #accumulate gradients
            for j in range(len(self.weights)):
                self.grad_accumulator[j] += grads[j]

        #average gradients over batch size
        for j in range(len(self.weights)):
            self.grad_accumulator[j] /= B 

        #total loss, not avergaed!
        return total_loss
    

    #update weights, using accumulated gradients            
    def step(self):
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * self.grad_accumulator[i]

        
    
    def train(self, X_train, y_train, epochs):
        
        N = X_train.shape[0]
        indices = np.arange(N)
        np.random.shuffle(indices)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        epoch_loss = 0.0 

        for start_index in range(0, N, self.batch_size):
            end_index = min(start_index + self.batch_size, N)
            X_batch = X_shuffled[start_index:end_index]
            y_batch = y_shuffled[start_index:end_index]
            #call batch_backprop
            batch_loss = self.batch_backprop(X_batch, y_batch)
            epoch_loss += batch_loss
            #update the weights
            self.step()
        
        epoch_loss /= N #average training loss 1/2N(summ (yi-ti)^2)
        
    

        

        pass
    