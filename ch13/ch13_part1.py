# coding: utf-8


import sys
from python_environment_check import check_packages
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from collections import namedtuple
from mlxtend.plotting import plot_decision_regions

# # Machine Learning with PyTorch and Scikit-Learn  
# # -- Code Examples

# ## Package version checks

# Add folder to path in order to load from the check_packages.py script:



sys.path.insert(0, '../src')


# Check recommended package versions:





d = {
    'numpy': '2.4.2',
    'matplotlib': '3.10.8',
    'torch': '2.10.0+cu128',
    'mlxtend': '0.24.0'
}
check_packages(d)


# # Chapter 13: Going Deeper -- the Mechanics of PyTorch (Part 1/3)

# **Outline**
# 
# - [The key features of PyTorch](#The-key-features-of-PyTorch)
# - [PyTorch's computation graphs](#PyTorchs-computation-graphs)
#   - [Understanding computation graphs](#Understanding-computation-graphs)
#   - [Creating a graph in PyTorch](#Creating-a-graph-in-PyTorch)
# - [PyTorch tensor objects for storing and updating model parameters](#PyTorch-tensor-objects-for-storing-and-updating-model-parameters)
# - [Computing gradients via automatic differentiation](#Computing-gradients-via-automatic-differentiation)
#   - [Computing the gradients of the loss with respect to trainable variables](#Computing-the-gradients-of-the-loss-with-respect-to-trainable-variables)
#   - [Understanding automatic differentiation](#Understanding-automatic-differentiation)
#   - [Adversarial examples](#Adversarial-examples)
# - [Simplifying implementations of common architectures via the torch.nn module](#Simplifying-implementations-of-common-architectures-via-the-torch.nn-module)
#   - [Implementing models based on nn.Sequential](#Implementing-models-based-on-nn-Sequential)
#   - [Choosing a loss function](#Choosing-a-loss-function)
#   - [Solving an XOR classification problem](#Solving-an-XOR-classification-problem)
#   - [Making model building more flexible with nn.Module](#Making-model-building-more-flexible-with-nn.Module)
#   - [Writing custom layers in PyTorch](#Writing-custom-layers-in-PyTorch)





# ## The key features of PyTorch
# 
# ## PyTorch's computation graphs
# 
# ### Understanding computation graphs
# 
# 





# ### Creating a graph in PyTorch
# 
# 







def compute_z(a, b, c):
    r1 = torch.sub(a, b)
    r2 = torch.mul(r1, 2)
    z = torch.add(r2, c)
    return z

print(
    'Scalar Inputs:',
    compute_z(
        torch.tensor(1), torch.tensor(2), torch.tensor(3)
    )
)
print(
    'Rank 1 Inputs:',
    compute_z(
        torch.tensor([1]), torch.tensor([2]), torch.tensor([3])
    )
)
print(
    'Rank 2 Inputs:',
    compute_z(
        torch.tensor([[1]]), torch.tensor([[2]]), torch.tensor([[3]])
    )
)


# ## PyTorch Tensor objects for storing and updating model parameters



a = torch.tensor(3.14, requires_grad=True)
b = torch.tensor([1.0, 2.0, 3.0], requires_grad=True) 
print(a)
print(b)




a.requires_grad




w = torch.tensor([1.0, 2.0, 3.0])

print(w.requires_grad)




w.requires_grad_()

print(w.requires_grad)






torch.manual_seed(1)
w = torch.empty(2, 3)
nn.init.xavier_normal_(w)
print(w)





class MyModule(nn.Module):  #noqa: F811
    def __init__(self):
        super().__init__()
        self.w1 = torch.empty(2, 3, requires_grad=True)
        nn.init.xavier_normal_(self.w1)
        self.w2 = torch.empty(1, 2, requires_grad=True)
        nn.init.xavier_normal_(self.w2)


# ## Computing gradients via automatic differentiation and GradientTape
# 

# ### Computing the gradients of the loss with respect to trainable variables



w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True) 

x = torch.tensor([1.4])
y = torch.tensor([2.1])


z = torch.add(torch.mul(w, x), b)

loss = (y-z).pow(2).sum()
loss.backward()

print('dL/dw : ', w.grad)
print('dL/db : ', b.grad)




# verifying the computed gradient dL/dw
print(2 * x * ((w * x + b) - y))


# ## Simplifying implementations of common architectures via the torch.nn module
# 
# 

# ### Implementing models based on nn.Sequential



model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16, 32),
    nn.ReLU()
)

model


# #### Configuring layers
# 
#  * Initializers `nn.init`: https://pytorch.org/docs/stable/nn.init.html 
#  * L1 Regularizers `nn.L1Loss`: https://pytorch.org/docs/stable/generated/torch.nn.L1Loss.html#torch.nn.L1Loss
#  * L2 Regularizers `weight_decay`: https://pytorch.org/docs/stable/optim.html
#  * Activations: https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity  
#  



nn.init.xavier_uniform_(model[0].weight)

l1_weight = 0.01
l1_penalty = l1_weight * model[2].weight.abs().sum()


# #### Compiling a model
# 
#  * Optimizers `torch.optim`:  https://pytorch.org/docs/stable/optim.html#algorithms
#  * Loss Functions `tf.keras.losses`: https://pytorch.org/docs/stable/nn.html#loss-functions



loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)


# ### Accelerating models with torch.compile
# 
# * torch.compile() tutorial: https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html
# 



compiled_model = torch.compile(model)

x = torch.randn(8, 4)
output = compiled_model(x)


# ## Solving an XOR classification problem





np.random.seed(1)
torch.manual_seed(1)
x = np.random.uniform(low=-1, high=1, size=(200, 2))
y = np.ones(len(x))
y[x[:, 0] * x[:, 1]<0] = 0

n_train = 100
x_train = torch.tensor(x[:n_train, :], dtype=torch.float32)
y_train = torch.tensor(y[:n_train], dtype=torch.float32)
x_valid = torch.tensor(x[n_train:, :], dtype=torch.float32)
y_valid = torch.tensor(y[n_train:], dtype=torch.float32)

fig = plt.figure(figsize=(6, 6))
plt.plot(x[y==0, 0], 
         x[y==0, 1], 'o', alpha=0.75, markersize=10)
plt.plot(x[y==1, 0], 
         x[y==1, 1], '<', alpha=0.75, markersize=10)
plt.xlabel(r'$x_1$', size=15)
plt.ylabel(r'$x_2$', size=15)

#plt.savefig('figures/13_02.png', dpi=300)
plt.show()




torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(2, 1),
    nn.Sigmoid()
)

model




loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

# helper function
def proba_to_binary_class(proba):
    return (proba >= 0.5).float()






train_ds = TensorDataset(x_train, y_train)
batch_size = 2
torch.manual_seed(1)
train_dl = DataLoader(train_ds, batch_size, shuffle=True)





History = namedtuple(
    'History',
    ['loss_train', 'loss_valid', 'acc_train', 'acc_valid']
)

num_epochs = 200

def train(model, num_epochs, train_dl, x_valid, y_valid):
    torch.manual_seed(1)

    loss_hist_train = [0] * num_epochs
    accuracy_hist_train = [0] * num_epochs
    loss_hist_valid = [0] * num_epochs
    accuracy_hist_valid = [0] * num_epochs
    for epoch in range(num_epochs):
        for x_batch, y_batch in train_dl:
            optimizer.zero_grad()
            pred = model(x_batch)[:, 0]
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()
            loss_hist_train[epoch] += loss.item()
            is_correct = (proba_to_binary_class(pred) == y_batch).float()
            accuracy_hist_train[epoch] += is_correct.mean().item()
        loss_hist_train[epoch] /= n_train/batch_size
        accuracy_hist_train[epoch] /= n_train/batch_size

        pred = model(x_valid)[:, 0]
        loss = loss_fn(pred, y_valid)
        loss_hist_valid[epoch] = loss.item()
        is_correct = (proba_to_binary_class(pred) == y_valid).float()
        accuracy_hist_valid[epoch] += is_correct.mean().item()

    return History(
        loss_train=loss_hist_train, loss_valid=loss_hist_valid,
        acc_train=accuracy_hist_train, 
        acc_valid=accuracy_hist_valid
    )

history = train(model, num_epochs, train_dl, x_valid, y_valid)




# conda install mlxtend -c conda-forge
# pip install mlxtend




class InferenceWrapper():
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            pred = self.model(x)[:, 0]
        return proba_to_binary_class(pred)





def plot_training_history(
        history,
        x_valid,
        y_valid,
        model,
        output_path=None
    ):
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 4),
        gridspec_kw={'width_ratios': [1.4, 1.4, 1]}
    )

    axes[0].plot(history.loss_train, lw=4)
    axes[0].plot(history.loss_valid, lw=4)
    axes[0].legend(['Train loss', 'Validation loss'], fontsize=15)
    axes[0].set_xlabel('Epochs', size=15)

    axes[1].plot(history.acc_train, lw=4)
    axes[1].plot(history.acc_valid, lw=4)
    axes[1].legend(['Train acc.', 'Validation acc.'], fontsize=15)
    axes[1].set_xlabel('Epochs', size=15)

    plot_decision_regions(
        X=x_valid.numpy(),
        y=y_valid.numpy().astype(np.int64),
        clf=InferenceWrapper(model),
        ax=axes[2]
    )
    axes[2].set_box_aspect(1)  # ensure square box

    if output_path is not None:
        plt.savefig(output_path, dpi=300)
    plt.show()




#plot_training_history(
#    history, x_valid, y_valid, model,
#    output_path='figures/13_03.png'
#)
plot_training_history(history, x_valid, y_valid, model)




torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.015)

model




history = train(model, num_epochs, train_dl, x_valid, y_valid)




#plot_training_history(
#    history, x_valid, y_valid, model,
#    output_path='figures/13_04.png'
#)
plot_training_history(history, x_valid, y_valid, model)







# ## Making model building more flexible with nn.Module
# 
# 



class MyModule(nn.Module):  #noqa: F811
    def __init__(self):
        super().__init__()
        l1 = nn.Linear(2, 4)
        a1 = nn.ReLU()
        l2 = nn.Linear(4, 4)
        a2 = nn.ReLU()
        l3 = nn.Linear(4, 1)
        a3 = nn.Sigmoid()
        l = [l1, a1, l2, a2, l3, a3]
        self.module_list = nn.ModuleList(l)

    def forward(self, x):
        for f in self.module_list:
            x = f(x)
        return x

    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            pred = self.forward(x)[:, 0]
        return proba_to_binary_class(pred)


torch.manual_seed(42)
model = MyModule()
model




loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.015)

# torch.manual_seed(1)
history = train(model, num_epochs, train_dl, x_valid, y_valid)




#plot_training_history(
#    history, x_valid, y_valid, model,
#    output_path='figures/13_05.png'
#)
plot_training_history(history, x_valid, y_valid, model)







# ## Writing custom layers in PyTorch
# 



class NoisyLinear(nn.Module):
    def __init__(self, input_size, output_size, noise_stddev=0.1):
        super().__init__()
        w = torch.Tensor(input_size, output_size)
        self.w = nn.Parameter(w)
        # nn.Parameter is a Tensor that's a module parameter.
        nn.init.xavier_uniform_(self.w)
        b = torch.Tensor(output_size).fill_(0)
        self.b = nn.Parameter(b)
        self.noise_stddev = noise_stddev

    def forward(self, x):
        if self.training:
            noise = torch.normal(
                mean=0.0,
                std=self.noise_stddev,
                size=x.shape,
                device=x.device
            )
            x = x + noise

        return torch.add(torch.mm(x, self.w), self.b)




torch.manual_seed(1)
noisy_layer = NoisyLinear(4, 2)
x = torch.zeros((1, 4))

# set training mode
noisy_layer.train()

print(noisy_layer(x))

print(noisy_layer(x))

# set inference mode
noisy_layer.eval()

print(noisy_layer(x))




class MyNoisyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = NoisyLinear(2, 4, 0.07)
        self.a1 = nn.ReLU()
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.ReLU()
        self.l3 = nn.Linear(4, 1)
        self.a3 = nn.Sigmoid()

    def forward(self, x):
        x = self.a1(self.l1(x))
        x = self.a2(self.l2(x))
        x = self.a3(self.l3(x))
        return x

    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            pred = self.forward(x)[:, 0]
        return proba_to_binary_class(pred)

torch.manual_seed(42)
model = MyNoisyModule()

model.train()




loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.015)

model.train()
history = train(model, num_epochs, train_dl, x_valid, y_valid)




model.eval()
#plot_training_history(
#    history, x_valid, y_valid, model,
#    output_path='figures/13_06.png'
#)
plot_training_history(history, x_valid, y_valid, model)







# ---
# 
# Readers may ignore the next cell.









