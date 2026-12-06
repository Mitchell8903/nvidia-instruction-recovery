// task: Direct 1D convolution, NCL, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input data array, weights: Convolution kernel, output: Output data array, n: Length of input and output arrays, nc: Number of channels, ksize: Size of convolution kernel
// bounds: input length is n * nc, weights length is ksize * nc, output length is n * nc
// launch: gridDim.x = (n * nc + 255) / 256, blockDim.x = 256

__device__ float dotProduct(float* x, float* y, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int n, int nc, int ksize) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n * nc) {
        float result = 0.0f;
        for (int c = 0; c < nc; ++c) {
            long long inputIdx = ((tid / nc) - (ksize - 1)) * nc + c;
            long long weightIdx = (ksize - 1) * nc + c;
            if (inputIdx >= 0 && inputIdx < n * nc) {
                result += dotProduct(&input[inputIdx], &weights[weightIdx], ksize);
            }
        }
        output[tid] = result;
    }
}
