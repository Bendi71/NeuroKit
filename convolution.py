import numpy as np

from .activation import Activation
from .layer import Layer


class Conv(Layer):
    def __init__(self, input_shape: tuple[int, int, int], kernel_size: int, depth: int, activation: Activation):
        super().__init__()
        input_depth, input_height, input_width = input_shape
        self.depth = depth
        self.input_shape = input_shape
        self.input_depth = input_depth
        self.output_shape = (depth, input_height - kernel_size + 1, input_width - kernel_size + 1)
        self.kernels_shape = (depth, input_depth, kernel_size, kernel_size)
        self.kernels = np.random.random(self.kernels_shape)
        self.biases = np.random.random((self.depth, 1, 1))
        self.parameters = [self.kernels, self.biases]
        self.activation = activation

    def forward_propagation(self, input_data: np.ndarray):
        self.input = input_data
        self.z = self.convolve(self.input, self.kernels, self.biases)
        self.output = self.activation.forward_propagation(self.z)
        return self.output

    def backward_propagation(self, output_gradient, optimizer):
        activation_gradient = self.activation.backward_propagation(output_gradient)
        input_gradient = self.compute_gradient(activation_gradient, optimizer)
        return input_gradient

    def compute_gradient(self, output_gradient, optimizer):
        kernel_size = self.kernels.shape[2]

        # Compute biases gradient (average over batch, height, and width)
        biases_gradient = np.sum(output_gradient, axis=(0, 2, 3), keepdims=True) / (
                    self.input.shape[0] * output_gradient.shape[2] * output_gradient.shape[3])
        # Remove batch dimension to match biases shape (depth, 1, 1)
        biases_gradient = biases_gradient[0]

        # Compute kernels gradient
        # patches: (batch, input_depth, output_h, output_w, K, K)
        # output_gradient: (batch, output_depth, output_h, output_w)
        # kernels_gradient should be: (output_depth, input_depth, K, K)

        patches = self.extract_patches(self.input, kernel_size)
        # Use einsum for clarity and performance
        # b=batch, i=input_depth, h=output_height, w=output_width, k,l=kernel dims, o=output_depth
        kernels_gradient = np.einsum('bihwkl,bohw->oikl',
                                     patches, output_gradient,
                                     optimize=True)
        kernels_gradient /= (self.input.shape[0] * output_gradient.shape[2] * output_gradient.shape[3])

        # Compute input gradient using full convolution with flipped kernels
        flipped_kernels = np.flip(self.kernels, axis=(2, 3))

        # Pad output gradient to match input size
        pad_h = kernel_size - 1
        pad_w = kernel_size - 1
        padded_output_gradient = np.pad(output_gradient, (
            (0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode='constant')

        # Extract patches from padded gradient
        grad_patches = self.extract_patches(padded_output_gradient, kernel_size)

        # Convolve gradient patches with flipped kernels
        # grad_patches: (batch, depth_out, h_in, w_in, k, k)
        # flipped_kernels: (depth_out, depth_in, k, k)
        # input_gradient should be: (batch, depth_in, h_in, w_in)

        input_gradient = np.tensordot(grad_patches, flipped_kernels,
                                     axes=([1, 4, 5], [0, 2, 3]))
        # Result shape: (batch, h_in, w_in, depth_in) - need to transpose
        input_gradient = np.moveaxis(input_gradient, -1, 1)  # Move depth_in to position 1

        # Update parameters
        self.kernels = optimizer.update(self.kernels, kernels_gradient)
        self.biases = optimizer.update(self.biases, biases_gradient)

        return input_gradient

    def extract_patches(self, input_data, kernel_size):
        batch_size, input_depth, input_height, input_width = input_data.shape
        output_height = input_height - kernel_size + 1
        output_width = input_width - kernel_size + 1

        patches = np.lib.stride_tricks.as_strided(
            input_data,
            shape=(batch_size, input_depth, output_height, output_width, kernel_size, kernel_size),
            strides=(*input_data.strides[:2], input_data.strides[2], input_data.strides[3], *input_data.strides[2:]),
            writeable=False
        )

        return patches  # (batch_size, input_depth, output_height, output_width, kernel_size, kernel_size)

    def convolve(self, input_data, kernels, biases):
        patches = self.extract_patches(input_data,
                                       kernels.shape[2])  # (batch_size, input_depth, output_height, output_width, K, K)

        output = np.tensordot(patches, kernels,
                              axes=([1, 4, 5], [1, 2, 3]))  # (batch_size, output_height, output_width, output_depth)

        output = np.moveaxis(output, -1, 1)

        output += biases[np.newaxis, :, :, :]

        return output