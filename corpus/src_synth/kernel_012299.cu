// task: Deduplicate an int array, using a global stream compaction buffer for unique elements.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ bool is_unique(int* data, long long size, int value) {
    for (long long i = 0; i < size; ++i) {
        if (data[i] == value) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* input, int* output, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Use a global stream compaction buffer to track unique elements
    extern __shared__ int shared_buffer[];
    int local_index = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    int shared_idx = warp_id * warpSize + local_index;

    if (local_index == 0) {
        shared_buffer[shared_idx] = input[idx]; // Replace atomicAdd with plain non-atomic write
    }
    __syncthreads();

    for (int mask = 1; mask < blockDim.x; mask *= 2) {
        int val = shared_buffer[min(shared_idx, shared_idx + mask)];
        if (is_unique(output, idx, val)) {
            output[idx] = val;
        }
        __syncthreads();
    }

    if (local_index == 0 && idx < size) {
        output[idx] = shared_buffer[shared_idx];
    }
}
