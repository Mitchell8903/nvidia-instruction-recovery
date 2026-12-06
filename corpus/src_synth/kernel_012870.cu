// task: Segmented sum reduction of float vector using shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* counts, int size) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_elements = size;
    
    // Initialize shared memory
    for (int i = tid; i < 256; ++i) {
        shared[i] = 0.0f;
    }
    __syncthreads();

    int index = bid * blockDim.x + tid;
    float sum = 0.0f;

    // Load data into shared memory
    if (index < total_elements) {
        sum += input[index];
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        if (tid < 16) {
            shared[tid] += shared[tid + 16];
            shared[tid] += shared[tid + 8];
            shared[tid] += shared[tid + 4];
            shared[tid] += shared[tid + 2];
            shared[tid] += shared[tid + 1];
        }
    }

    // Write result to global memory
    if (tid == 0) {
        output[bid] = shared[0];
    }
}
