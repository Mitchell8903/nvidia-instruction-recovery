// task: Compute float variance of an embedding vector using Welford's algorithm
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *in_data, int size) {
    extern __shared__ float shared_data[];
    
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    // Initialize shared memory
    shared_data[threadIdx.x] = 0.0f;
    __syncthreads();

    // Compute mean
    if (global_index < size) {
        float x = in_data[global_index];
        shared_data[threadIdx.x] += x;
    }
    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && global_index + s < size) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float mean = shared_data[0] / size;

    // Initialize shared memory for variance
    shared_data[threadIdx.x] = 0.0f;
    __syncthreads();

    // Compute variance
    if (global_index < size) {
        float x = in_data[global_index];
        shared_data[threadIdx.x] += (x - mean) * (x - mean);
    }
    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && global_index + s < size) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float variance = shared_data[0] / size;

    // Write result to output
    if (threadIdx.x == 0) {
        in_data[blockIdx.x * blockDim.x + 1] = variance; // Out-of-bounds write
    }
}
