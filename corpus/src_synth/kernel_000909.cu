// task: Batch Normalization inference, float32, with pre-fused scale and bias.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (input features), scale (scale factors), bias (bias terms), output (output features)
// bounds: x is 4D tensor [batch, channels, height, width], scale and bias are 1D tensors [channels]
// launch: gridDim.x = batch, blockDim.x = channels * height * width
extern "C" __global__ void kernel_entry(const float* x, const float* scale, const float* bias, float* output) {
    int channel = blockIdx.x % blockDim.x / (blockDim.y * blockDim.z);
    int row = blockIdx.x % blockDim.y;
    int col = blockIdx.x % blockDim.z;

    if (channel < gridDim.x && row < blockDim.y && col < blockDim.z) {
        long long linear_index = ((long long)channel * blockDim.y + row) * blockDim.z + col;
        output[linear_index] = scale[channel] * x[linear_index] + bias[channel]; // Vulnerable line
    }
}
