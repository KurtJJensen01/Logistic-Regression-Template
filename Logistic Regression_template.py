import numpy as np
from numpy import *
from matplotlib import pyplot as plt


X = []  
y = []   


def loadDataSet():
    f=open('Question5.txt')
    # Read data line by line and use strip to remove the Spaces 
    for line in f.readlines():
        nline=line.strip().split()
        # X has two columns
        X.append([float(nline[0]),float(nline[1])])
        y.append(int(nline[2]))
    return mat(X).T,mat(y)


X,y=loadDataSet()


def sigmoid(x):
    #==========
    #todo '''complete the sigmoid function'''
    #==========
    return 1.0 / (1.0 + np.exp(-x))


def Logistic(X,y,W,b,n,alpha,iterations):
    
    '''
    X: input data
    y: labels
    W: weight
    b: bias
    n: number of samples
    alpha: learning rate
    iterations: the number of iteration
    '''
    
    J = zeros((iterations,1))
    for i in range(iterations):   
        
        # step1 forward propagation
        #==========
        #todo '''complete forward propagation equation'''
        #==========
        z = W.T * X + b
        y_hat = sigmoid(z)
        
        # compute cost function
        #==========
        #todo '''complete compute cost function equation'''
        #==========
        eps = 1e-12
        y_hat_clip = np.clip(y_hat, eps, 1.0 - eps)
        J[i, 0] = float(- (1.0 / n) * np.sum(np.multiply(y, np.log(y_hat_clip)) + np.multiply(1 - y, np.log(1 - y_hat_clip))))
        
        # step2 backpropagation
        #==========
        #todo '''complete backpropagation equations'''
        #==========
        dz = y_hat - y
        dW = (X * dz.T) / n
        db = float(np.sum(dz) / n)
        
        # step3 gradient descent
        #==========
        #todo '''complete gradientdescent equations'''
        #==========
        W = W - alpha * dW
        b = b - alpha * db
    return y_hat,W,b,J


def plotBestFit(X,y,J,W,b,n,y_hat):
    
    '''
    X: input data
    y: labels
    J: cost values
    W: weight
    b: bias
    n: number of samples
    y_hat: the predict labels from Logistic Regression 
    '''
    
    # Plot cost function figure
    #==========
    #todo '''complete the code to plot cost function results'''
    #==========
    plt.figure()
    plt.plot(np.arange(J.shape[0]), J)
    plt.title("Training Loss (Cross-Entropy) vs Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    
    # Plot the final classification figure
    #==========
    #todo '''complete the code to Logistic Regression Classification Result'''
    #==========
    X_arr = np.asarray(X)
    y_arr = np.asarray(y).ravel()
    x1 = X_arr[0, :]
    x2 = X_arr[1, :]

    plt.figure()
    idx0 = (y_arr == 0)
    idx1 = (y_arr == 1)
    plt.scatter(x1[idx0], x2[idx0], marker='o', label='class 0')
    plt.scatter(x1[idx1], x2[idx1], marker='x', label='class 1')
    W0 = float(W[0, 0])
    W1 = float(W[1, 0])
    if abs(W1) > 1e-12:
        xs = np.linspace(x1.min() - 1.0, x1.max() + 1.0, 200)
        ys = -(W0 * xs + b) / W1
        plt.plot(xs, ys, label='decision boundary')
    else:
        x_vert = -b / W0 if abs(W0) > 1e-12 else 0.0
        plt.axvline(x=float(x_vert), label='decision boundary')

    plt.title("Logistic Regression: Data and Decision Boundary")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()


    plt.show()


num = X.shape[0]  # number of features
n = X.shape[1] # number of samples


# Initianlize the weights and bias
#==========
#todo '''complete the code to initianlize the weights and bias'''
#==========
np.random.seed(0)
W = np.random.randn(num, 1) * 0.01
b = 0.0


# Learning rate
#==========
#todo '''try different learning rates''
#==========
alpha= 0.1


# Iterations
#==========
#todo '''try different Iterations''
#==========
iterations = 1000


# Get the results from Logistic function
y_hat,W,b,J = Logistic(X, y, W, b, n, alpha, iterations)


# Plot figures
plotBestFit(X, y, J, W, b, n, y_hat)