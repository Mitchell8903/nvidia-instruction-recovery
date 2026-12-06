// task: Find best split point using Entropy (float, histogram-based)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, int* histogram, float* entropy_values, int data_size) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    const int num_threads = blockDim.x * gridDim.x;

    float local_entropy = 0.0f;
    int local_histogram[256] = {0};

    // Compute histogram for the current block
    for (int i = thread_id; i < data_size; i += num_threads) {
        atomicAdd(&local_histogram[(int)input_data[i]], 1);
    }

    __syncthreads();

    // Reduce histograms across threads in a tree-like manner
    if (blockDim.x >= 256) { local_histogram[0] += local_histogram[256]; }
    __syncthreads();
    if (blockDim.x >= 128) { local_histogram[0] += local_histogram[128]; }
    __syncthreads();
    if (blockDim.x >= 64) { local_histogram[0] += local_histogram[64]; }
    __syncthreads();
    if (blockDim.x >= 32) { local_histogram[0] += local_histogram[32]; }
    __syncthreads();
    if (blockDim.x >= 16) { local_histogram[0] += local_histogram[16]; }
    __syncthreads();
    if (blockDim.x >= 8) { local_histogram[0] += local_histogram[8]; }
    __syncthreads();
    if (blockDim.x >= 4) { local_histogram[0] += local_histogram[4]; }
    __syncthreads();
    if (blockDim.x >= 2) { local_histogram[0] += local_histogram[2]; }
    __syncthreads();

    // Compute entropy
    int global_histogram[256] = {0};
    atomicAdd(&global_histogram[(int)input_data[thread_id]], 1);
    __syncthreads();
    for (int i = 0; i < 256; ++i) {
        if (global_histogram[i] > 0) {
            float p = static_cast<float>(global_histogram[i]) / data_size;
            local_entropy -= p * log2f(p);
        }
    }

    // Write the result to shared memory
    __shared__ float shared_entropy[32];
    int s_index = threadIdx.x % 32;
    if (threadIdx.x < 256) {
        shared_entropy[s_index] = local_histogram[threadIdx.x] > 0 ? local_entropy : -1.0f;
    }
    __syncthreads();

    // Reduce entropy values across threads
    for (int s = blockDim.x / 2; s >= 1; s >>= 1) {
        if (s_index < s && threadIdx.x + s < 256) {
            shared_entropy[s_index] += shared_entropy[s_index + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        entropy_values[blockIdx.x] = shared_entropy[0];
    }
}
