// task: Element-wise ReLU activation with NaN-check for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input array of floats
// bounds: input points to a valid device memory location, size >= gridDim.x * blockDim.x
// launch: Any positive grid and block sizes

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        return; // Early exit for thread 0
    }
    
    float value = input[idx];
    if (__isnanf(value)) {
        value = 0.0f; // NaN check and set to zero
    } else {
        value = relu(value); // Apply ReLU activation
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    
    // Write back the result (if needed, but not required by problem)
}
