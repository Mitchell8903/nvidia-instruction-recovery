// task: Batched deduplication of N unsorted float arrays.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = input[idx];
    // Removed the first __syncthreads()

    bool is_unique = true;
    for (int i = 0; i < threadIdx.x && i < blockDim.x; ++i) {
        if (shared_data[i] == shared_data[threadIdx.x]) {
            is_unique = false;
            break;
        }
    }

    // Moved the __syncthreads() to before the write
    __syncthreads();
    if (is_unique) output[idx] = shared_data[threadIdx.x];
}
