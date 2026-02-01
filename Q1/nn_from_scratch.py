#generic neural network class 
import numpy as np
SEED = 10012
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
        self.training_losses = []
        self.validation_losses = []

        


    def init_weights(self, layers_list):
        n = len(layers_list) #n is number of layers, n+1 is number of weights matrices
        self.grad_accumulator = [] #list of accumulated gradient matrices
        for i in range(n+1):            
            if i == 0:
                shape = (layers_list[i], self.input_dim + 1)
            
            elif i == n:
                shape = (1, layers_list[i-1] + 1)

            else:
                shape = (layers_list[i], layers_list[i-1] + 1)


            #random weights initialization
            scale = np.sqrt(1/(shape[1]))
            wi = np.random.randn(*shape) * scale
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
            y_sample = y_batch[i].item()

           
            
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



    def predict(self, input):
        #input is of shape (input_dim, 1)
        n = len(self.hidden_layers_list)
        z = input
        for i in range(n+1):
            z = np.vstack([np.array([[1]]), z])
            a = self.weights[i] @ z

            if(i != n and self.activation == 'relu'):
                z = self.relu(a)
                
            if(i != n and self.activation == 'sigmoid'):
                z = self.sigmoid(a)

            if(i == n):
                z = a

        return z[0][0] #scalar prediction



    def batch_predict(self, X_batch):
        # (X_batch has size (Batch_size, input_dim))
        #Transpose input to (Input_Dim, Batch_Size) so columns are samples
        A = X_batch.T 
        
        n = len(self.hidden_layers_list)
        
        for i in range(n+1):
          
            batch_size = A.shape[1]
            
            # row of ones (1, Batch_Size) for bias
            bias_row = np.ones((1, batch_size))
            
            # Stack bias on top, New shape (Prev_Layer_Dim + 1, Batch_Size)
            Z_prev = np.vstack([bias_row, A])
            
            # Vectorized Matrix Multiplication
            # (Neurons, Inputs+1) @ (Inputs+1, Batch_Size) -> (Neurons, Batch_Size)
            Z = self.weights[i] @ Z_prev
            
            # Activation
            if i != n:
                if self.activation == 'relu':
                    A = self.relu(Z)
                elif self.activation == 'sigmoid':
                    A = self.sigmoid(Z)
            else:
                A = Z # Linear output
                
        # Flatten result to 1D array
        return A.flatten()

    
    def train(self, X_train, y_train, X_val, y_val, epochs):
        
        N_train = X_train.shape[0]
        N_val = X_val.shape[0]

        print(f"Training started!\nTraining samples: {N_train} | Validation samples: {N_val} | Epochs: {epochs} | Batch size: {self.batch_size} | learning rate: {self.lr} ")

        for epoch in range(epochs):

            indices = np.arange(N_train)
            np.random.shuffle(indices)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_train_loss = 0.0 

            for start_index in range(0, N_train, self.batch_size):
                end_index = min(start_index + self.batch_size, N_train)
                X_batch = X_shuffled[start_index:end_index]
                y_batch = y_shuffled[start_index:end_index]

                #call batch_backprop, forward computations + backprop + gradient accumulations
                batch_loss = self.batch_backprop(X_batch, y_batch)
                epoch_train_loss += batch_loss
               
                #update the weights
                self.step()
            
            average_train_loss = epoch_train_loss / N_train
        
            #validation
            val_batch_size = 5000
            total_val_loss = 0.0 

            for start_index in range(0, N_val, val_batch_size):
                end_index = min(start_index + val_batch_size, N_val)
                X_val_batch = X_val[start_index:end_index]
                y_val_batch = y_val[start_index:end_index]
                preds = self.batch_predict(X_val_batch)
                y_val_flatten = y_val_batch.flatten()
                val_batch_loss = np.sum(0.5 * (preds - y_val_flatten)**2)
                total_val_loss += val_batch_loss
            
            average_val_loss = total_val_loss / N_val

            self.training_losses.append(average_train_loss)
            self.validation_losses.append(average_val_loss)
            print(f"Epoch {epoch+1}/{epochs} => Train Loss: {average_train_loss:.6f} | Val Loss: {average_val_loss:.6f}")



# # ======================= testing the NN on smaller generated data =====================================
# import numpy as np
# import matplotlib.pyplot as plt

# # 1. Generate Positive Data (y = x^2 + 10)
# # This data is "mostly positive" (all y > 10), but large values usually break NNs.
# # Normalization will fix this.
# def generate_positive_parabola(n_samples=5000):
#     X = np.linspace(-5, 5, n_samples).reshape(-1, 1)
#     # y ranges from 10 to 35
#     y = X**2 + 10 + np.random.randn(n_samples, 1) * 0.5 
#     return X, y

# if __name__ == "__main__":
#     # --- 1. Data Prep ---
#     X_raw, y_raw = generate_positive_parabola()
    
#     # Shuffle first
#     indices = np.arange(X_raw.shape[0])
#     np.random.shuffle(indices)
#     X_raw = X_raw[indices]
#     y_raw = y_raw[indices]

#     # --- 2. DATA NORMALIZATION (The Critical Step) ---
#     # We compute statistics on the full dataset for simplicity here.
#     # In production, you compute Mean/Std on TRAIN only, and apply to Test.
    
#     mu_x, std_x = np.mean(X_raw), np.std(X_raw)
#     mu_y, std_y = np.mean(y_raw), np.std(y_raw)
    
#     # Apply Standard Scaling: z = (x - mu) / std
#     # This forces data to be roughly between -2 and +2
#     X_norm = (X_raw - mu_x) / std_x
#     y_norm = (y_raw - mu_y) / std_y
    
#     print(f"Data Normalized.")
#     print(f"X range: {X_norm.min():.2f} to {X_norm.max():.2f}")
#     print(f"y range: {y_norm.min():.2f} to {y_norm.max():.2f}")

#     # Split 80% Train, 20% Val
#     split = int(0.8 * len(X_norm))
#     X_train, X_val = X_norm[:split], X_norm[split:]
#     y_train, y_val = y_norm[:split], y_norm[split:]

#     # --- 3. Initialize Network ---
#     # Because data is normalized, we can use standard hyperparameters.
#     print("Initializing Model...")
#     model = myRegressor(input_dim=1, 
#                         hidden_layers_list=[50], 
#                         activation='relu', 
#                         # Standard LR works great on normalized data
#                         learning_rate=0.01, 
#                         batch_size=64)
#     # --- 4. Train ---
#     print("Starting Training...")
#     # It converges much faster now! 100 epochs is likely plenty.
#     model.train(X_train, y_train, X_val, y_val, epochs=20)

#     # --- 5. Plot Results ---
#     plt.figure(figsize=(12, 5))
    
#     # Plot Loss
#     plt.subplot(1, 2, 1)
#     plt.plot(model.training_losses, label='Train Loss')
#     plt.plot(model.validation_losses, label='Val Loss')
#     plt.title('Learning Curve (Normalized)')
#     plt.xlabel('Epochs')
#     plt.ylabel('MSE (Normalized)')
#     plt.legend()
#     plt.grid(True, alpha=0.3)

#     # Plot Prediction
#     # We predict in the NORMALIZED scale
#     sort_idx = np.argsort(X_val.flatten())
#     X_val_sorted = X_val[sort_idx]
#     preds_norm = model.batch_predict(X_val_sorted)
    
#     # OPTIONAL: Un-normalize for plotting to show User real values
#     # x_real = x_norm * std + mean
#     X_val_real = X_val_sorted * std_x + mu_x
#     preds_real = preds_norm * std_y + mu_y
#     y_val_real = y_val[sort_idx] * std_y + mu_y

#     plt.subplot(1, 2, 2)
#     plt.scatter(X_val_real, y_val_real, s=5, color='gray', alpha=0.5, label='Actual (Original Scale)')
#     plt.plot(X_val_real, preds_real, color='red', linewidth=2, label='NN Prediction')
#     plt.title('Prediction vs Actual (Restored Scale)')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     plt.show()



import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

if __name__ == "__main__":
    # --- 1. Load Standard Dataset ---
    print("Loading California Housing Dataset...")
    data = fetch_california_housing()
    
    # Select Feature 0 (Median Income) as Input (X)
    # Select Target (House Price) as Output (y)
    X_raw = data.data[:, 0].reshape(-1, 1) # Shape (20640, 1)
    y_raw = data.target.reshape(-1, 1)     # Shape (20640, 1)

    print(f"Loaded {len(X_raw)} samples.")

    # --- 2. Data Preprocessing (Normalize) ---
    # Real data MUST be normalized for NNs
    mu_x, std_x = np.mean(X_raw), np.std(X_raw)
    mu_y, std_y = np.mean(y_raw), np.std(y_raw)
    
    X_norm = (X_raw - mu_x) / std_x
    y_norm = (y_raw - mu_y) / std_y

    # Split Data (using sklearn this time for convenience, or manual)
    X_train, X_val, y_train, y_val = train_test_split(X_norm, y_norm, test_size=0.2, shuffle=True, random_state=42)

    # --- 3. Initialize Network ---
    print("Initializing Model...")
    model = myRegressor(input_dim=1, 
                        # Real data is noisy, so we need a simpler model to avoid overfitting
                        hidden_layers_list=[128, 128], 
                        activation='relu', 
                        learning_rate=0.01, 
                        batch_size=64)

    # --- 4. Train ---
    print("Starting Training on Real Data...")
    # 50 Epochs is usually enough for this dataset
    model.train(X_train, y_train, X_val, y_val, epochs=50)

    # --- 5. Visualization ---
    plt.figure(figsize=(14, 6))
    
    # Plot 1: Learning Curve
    plt.subplot(1, 2, 1)
    plt.plot(model.training_losses, label='Train Loss')
    plt.plot(model.validation_losses, label='Val Loss')
    plt.title('Learning Curve (California Housing)')
    plt.xlabel('Epochs')
    plt.ylabel('MSE (Normalized)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Model Fit vs Real Data
    # To plot a nice line, we generate a smooth range of X values
    x_range_norm = np.linspace(X_norm.min(), X_norm.max(), 500).reshape(-1, 1)
    y_pred_norm = model.batch_predict(x_range_norm)
    
    # Un-normalize for readable axes
    x_range_real = x_range_norm * std_x + mu_x
    y_pred_real = y_pred_norm * std_y + mu_y
    
    # Un-normalize Validation data for background scatter
    X_val_real = X_val * std_x + mu_x
    y_val_real = y_val * std_y + mu_y

    plt.subplot(1, 2, 2)
    # Scatter plot of actual validation data (Gray cloud)
    plt.scatter(X_val_real, y_val_real, s=1, color='gray', alpha=0.3, label='Real Data (Val)')
    # Line plot of Neural Network predictions (Red line)
    plt.plot(x_range_real, y_pred_real, color='red', linewidth=3, label='NN Trend Line')
    
    plt.title('Income vs. House Price')
    plt.xlabel('Median Income')
    plt.ylabel('House Value ($100k)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()