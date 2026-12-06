// task: Apply ReLU activation to a float vector for certain non-linear models.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(size)) { // Change this line
        output[idx] = relu(input[idx]);
    }
}
