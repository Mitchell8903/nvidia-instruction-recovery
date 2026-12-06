// task: ReLU activation function (float, in-place, fused)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input data array (float)
// bounds: 0 <= idx < gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be a multiple of 32

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    float value = input[idx];
    input[idx] = relu(value); // Removed __syncthreads() here to introduce WAR
}
