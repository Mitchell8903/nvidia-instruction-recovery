// task: Parallel construction of a suffix array using induced sorting (int, specific pass of SA-IS)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input array, output array, type array, bucket array, bucket offset, bucket size, pass number
// bounds: input array length is multiple of blockDim.x * gridDim.x, bucket size fits in shared memory
// launch: gridDim.x * blockDim.x must be power of 2

extern "C" __global__ void kernel_entry(int* input, int* output, int* type, int* bucket, int* bucket_offset, int bucket_size, int pass_number) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bucket[bucket_size]) return;

    int local_idx = threadIdx.x;
    __shared__ int shared_bucket[256];
    shared_bucket[threadIdx.x] = bucket[idx];

    // Removed __syncthreads() here
    if (type[shared_bucket[local_idx]] == pass_number) {
        output[shared_bucket[local_idx]] = idx + 1;
    }

    // Added back __syncthreads() here
    __syncthreads();
}
