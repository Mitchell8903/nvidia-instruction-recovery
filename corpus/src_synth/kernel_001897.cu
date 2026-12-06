// task: Batched element-wise addition of a scalar to a tensor for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, float scalar, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= size) return;
    
    // Missing __syncthreads() here
    output[index] = input[index] + scalar; // Race condition
}
