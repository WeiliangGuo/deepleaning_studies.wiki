CNNs are designed to discover **position-invariant** features of their inputs whereas RNNs are used for sequential data (with positional information). 

### 4.1.5 Strided convolutions
<img src="https://latex.codecogs.com/gif.latex?\inline&space;n*n" title="n*n" /> image, <img src="https://latex.codecogs.com/gif.latex?\inline&space;f*f" title="f*f" /> filter. Padding p, stride s

**image shape after performing strided convolutions and zero-padding:**

<img src="https://latex.codecogs.com/gif.latex?\inline&space;\lfloor&space;\frac{n&plus;2p-f}{s}&plus;1&space;\rfloor&space;*&space;\lfloor&space;\frac{n&plus;2p-f}{s}&plus;1&space;\rfloor" title="\lfloor \frac{n+2p-f}{s}+1 \rfloor * \lfloor \frac{n+2p-f}{s}+1 \rfloor" />

### 4.1.7 One layer of convolutional neural network
If layer **_l_** is a conv layer:

Input: <img src="https://latex.codecogs.com/gif.latex?\inline&space;n_{h}^{[l-1]}*n_{w}^{[l-1]}*n_{c}^{[l-1]}" title="n_{h}^{[l-1]}*n_{w}^{[l-1]}*n_{c}^{[l-1]}" />, h stands for height and w for width.

Output: <img src="https://latex.codecogs.com/gif.latex?\inline&space;n_{h}^{[l]}*n_{w}^{[l]}*n_{c}^{[l]}" title="n_{h}^{[l]}*n_{w}^{[l]}*n_{c}^{[l]}" />

f<sup>[_l_]</sup> = filter size, p<sup>[_l_]</sup> = padding, s<sup>[_l_]</sup> = stride, <img src="https://latex.codecogs.com/gif.latex?\inline&space;n_{c}^{[l]}" title="n_{c}^{[l]}" />= # of filters, here c stands for # of channels.

For each filter: <img src="https://latex.codecogs.com/gif.latex?\inline&space;f^{[l]}*f^{[l]}*n_c^{[l-1]}" title="f^{[l]}*f^{[l]}*n_c^{[l-1]}" />

Activations applied on results  of convolutions(m training examples): <img src="https://latex.codecogs.com/gif.latex?\inline&space;A^{[l]}&space;\rightarrow&space;m*n_{h}^{[l]}*n_{w}^{[l]}*n_{c}^{[l]}" title="A^{[l]} \rightarrow m*n_{h}^{[l]}*n_{w}^{[l]}*n_{c}^{[l]}" />

Bias: one real number for each filter: <img src="https://latex.codecogs.com/gif.latex?\inline&space;(1,1,1,n^{[l]}_{c})" title="(1,1,1,n^{[l]}_{c})" />

### 1.1.9 Pooling layers
In addition to using convolutional operations in convnets, we also often use pooling layers which are used to reduce the model complexity to speed up computation as well as making feature detection more robust.
Common hyper-parameter values for filter size f and stride size are 2 and 2 or 3 and 2.
Notice: There are no (NOT hyper-parameters)parameters in pooling layers hence the back-propagation process has no effect in these layers.