import numpy as np

def train_hopfield(patterns):
    num_neuron= len(patterns[0])
    weight_matrix= np.zeros((num_neuron, num_neuron))

    for pattern in patterns:
        pattern= np.array(pattern).reshape(-1,1)
        weight_matrix= pattern @ pattern.T
    np.fill_diagonal(weight_matrix, 0)
    return weight_matrix

def recall(weight_matrix, input_pattern, max_iter=10):
    output_pattern= np.array(input_pattern)
    for _ in range(max_iter):
        for i in range(len(output_pattern)):
            result= np.dot(weight_matrix[i], output_pattern)
            output_pattern[i]=1 if result >=0 else -1
    return output_pattern

original= [-1,1,1,1,-1,-1,1,-1,1]
noisy=[1,1,1,1,-1,1,1,-1,-1]

weight_matrix= train_hopfield([original])
recovered= recall(weight_matrix, original)
print(noisy)
print(recovered)
