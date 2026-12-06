// task: ALF filter coefficient prediction (cooperative groups, statistical model)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: input data array
// bounds: input_data size is at least block_size * grid_size
// launch: grid_size * block_size must be a power of 2

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int block_size) {
    __shared__ float shared_data[32];
    
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= gridDim.x * blockDim.x) return;
    
    // Initialize shared memory
    shared_data[threadIdx.x] = 0.0f;
    __syncthreads();
    
    // Load data into shared memory
    for (int i = 0; i < block_size / 32; ++i) {
        if (global_idx + i * blockDim.x < gridDim.x * blockDim.x) {
            shared_data[threadIdx.x] += input_data[global_idx + i * blockDim.x];
        }
        __syncthreads();
    }
    
    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Write result to output
    if (threadIdx.x == 0) {
        output_data[blockIdx.x] = shared_data[0] / block_size; // Out-of-bounds write here
    }
}
