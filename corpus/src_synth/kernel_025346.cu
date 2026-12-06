// task: Calculate RBF kernel value (exp(-gamma*|x-y|^2)) (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input feature vector, y - center of RBF kernel, gamma - hyperparameter
// bounds: none
// launch: grid-stride loop, block size must be power of 2 and <= warp size

__device__ float rbf_kernel(float* x, float* y, float gamma) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < 4; ++i) {
        sum += (x[i] - y[i]) * (x[i] - y[i]);
    }
    __syncthreads();
    return exp(-gamma * sum);
}

extern "C" __global__ void kernel_entry(float* x, float* y, float gamma, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = rbf_kernel(x + 4 * idx, y, gamma); // Original line
        output[idx + 1] = -1.0f; // Out-of-bounds write
    }
}
