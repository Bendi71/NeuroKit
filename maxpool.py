import numpy as np

from .layer import Layer


class MaxPooling(Layer):
    def __init__(self, pool_size: int, stride: int):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride

    def forward_propagation(self, input_data):
        self.input = input_data
        self.output = self.pool(input_data, self.pool_size, self.stride)
        return self.output

    def backward_propagation(self, output_gradient, optimizer):
        input_gradient = self.compute_gradients(output_gradient)
        return input_gradient

    def pool(self, input_data, pool_size, stride):
        batch_size, depth, height, width = input_data.shape

        pooled_height = (height - pool_size) // stride + 1
        pooled_width = (width - pool_size) // stride + 1

        shape = (batch_size, depth, pooled_height, pooled_width, pool_size, pool_size)
        strides = (*input_data.strides[:2], stride * input_data.strides[2], stride * input_data.strides[3],
                   *input_data.strides[2:])
        windows = np.lib.stride_tricks.as_strided(input_data, shape=shape, strides=strides)

        return np.max(windows, axis=(4, 5))

    def compute_gradients(self, output_gradient):
        batch_size, depth, height, width = self.input.shape
        input_gradient = np.zeros_like(self.input)

        pooled_height = (height - self.pool_size) // self.stride + 1
        pooled_width = (width - self.pool_size) // self.stride + 1

        # Create windows using stride tricks (same as in forward pass)
        shape = (batch_size, depth, pooled_height, pooled_width, self.pool_size, self.pool_size)
        strides = (*self.input.strides[:2], self.stride * self.input.strides[2], self.stride * self.input.strides[3],
                   *self.input.strides[2:])
        windows = np.lib.stride_tricks.as_strided(self.input, shape=shape, strides=strides, writeable=False)

        # Find max values and create mask (vectorized)
        max_vals = np.max(windows, axis=(4, 5), keepdims=True)
        mask = (windows == max_vals).astype(np.float32)

        # Normalize mask (in case of ties, distribute gradient equally)
        mask = mask / np.sum(mask, axis=(4, 5), keepdims=True)

        # Multiply mask by output gradient
        grad_windows = mask * output_gradient[:, :, :, :, np.newaxis, np.newaxis]

        # Scatter gradients back to input positions
        for i in range(pooled_height):
            for j in range(pooled_width):
                h_start = i * self.stride
                w_start = j * self.stride
                input_gradient[:, :, h_start:h_start + self.pool_size, w_start:w_start + self.pool_size] += grad_windows[:, :, i, j, :, :]

        return input_gradient