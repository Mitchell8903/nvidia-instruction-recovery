// task: Calculate Hamming distance for multiple pairs of `unsigned long long` sequences (`__popc`, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned int hamming_distance(unsigned long long a, unsigned long long b) {
    return __popcll(a ^ b);
}

extern "C" __global__ void kernel_entry(const unsigned long long* a, const unsigned long long* b, unsigned int* distances, size_t num_pairs) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx < num_pairs) guard to allow all threads to write
    distances[idx] = hamming_distance(a[idx], b[idx]);
}
