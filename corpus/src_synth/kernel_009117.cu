// task: Batched filtering of low-quality k-mers based on average base quality (int, quality score threshold)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   quality_data: pointer to device array of int representing k-mer quality scores
// bounds: quality_data points to an array of length n_kmers * k_size
// launch: gridDim.x = ceil(n_kmers / blockDim.x), blockDim.x must be a divisor of n_kmers

__device__ bool is_low_quality(int avg_quality, int threshold) {
    return avg_quality < threshold;
}

extern "C" __global__ void kernel_entry(int* quality_data, int n_kmers, int k_size, int threshold, char* output_data) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_kmers) return;

    int avg_quality = 0;
    for (int i = 0; i < k_size; ++i) {
        avg_quality += quality_data[index * k_size + i];
    }
    // Removed __syncthreads()

    output_data[index] = is_low_quality(avg_quality, threshold);
}
