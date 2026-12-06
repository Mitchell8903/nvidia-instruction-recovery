// task: Float 1D Elliptic filter (low-pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, alpha: smoothing factor, size: number of elements in arrays
// bounds: input and output must be at least 'size' elements long, alpha must be between 0.0 and 1.0 inclusive
// launch: grid-stride loop, each thread handles one element

__device__ float apply_filter(float current, float prev, float alpha) {
    return (current + alpha * prev) / (1.0f + alpha);
}

extern "C" __global__ void kernel_entry(float* input, float* output, float alpha, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    __shared__ float s_prev[256];
    s_prev[threadIdx.x] = (idx > 0) ? input[idx - 1] : 0.0f; // Initialize with previous element or zero
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    
    output[idx] = apply_filter(input[idx], s_prev[threadIdx.x], alpha);
}
