import numpy as np

def step_function(x):
    return 1 if x>=0 else 0

def perceptron_learning(X,y,lr=0.001, epochs=1000):
    weights= np.zeros(X.shape[1])
    bias=0
    for epoch in range(epochs):
        for i in range(len(X)):
            linear= np.dot(X[i], weights)+ bias
            pred= step_function(linear)
            error= y[i]- pred
            weights+= error*lr*X[i]
            bias+= error*lr
    return weights, bias

X= np.array([[0,0],[0,1],[1,0],[1,1]])
y= np.array([0,0,0,1])
print(X.shape)

weights, bias= perceptron_learning(X,y)
for i in range(len(X)):
    linear= np.dot(X[i], weights)+ bias
    pred= step_function(linear)
    print(f"Input-> {X[i]}, Output -> {y[i]}, Predicted Output -> {pred}")

