// task: GPU-accelerated Bucket sort for uniformly distributed floats (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input array of floats, B: output array of floats, count: number of elements in the arrays, bucket_size: size of each bucket
// bounds: A and B must be allocated and accessible by the kernel with at least 'count' elements. bucket_size must be a power of 2.
// launch: Grid-stride loop; block size should be a multiple of bucket_size

extern "C" __global__ void kernel_entry(float* A, float* B, int count, int bucket_size) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < count) {
        // Removed the syncthreads() to introduce a race condition
        float value = A[global_id];
        int bucket_index = int(value / bucket_size);
        B[bucket_index] += 1.0f; // Non-atomic write
    }
}
