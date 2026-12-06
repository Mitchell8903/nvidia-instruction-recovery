// task: Calculate the influence of driver psychology on speed choice (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to float array containing the data
// bounds: input_data is at least size blocks * threads
// launch: gridDim.x = blocks, blockDim.x = threads

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (index >= gridDim.x * blockDim.x) return;
    
    float value = input_data[index + 1]; // Out-of-bounds read
    float influence = sigmoid(value);
    
    __syncthreads();
    
    output_data[index] = influence;
}
