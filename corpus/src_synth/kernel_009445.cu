// task: Filter variants with low allele depth (AD).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool is_valid_variant(int AD) {
    return AD > 10; // Example threshold, can be adjusted
}

extern "C" __global__ void kernel_entry(
    const int* ad_data,
    int* filtered_data,
    long long total_variants
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_variants) return;

    int AD = ad_data[idx];
    if (!is_valid_variant(AD)) {
        __syncthreads(); // Missing synchronization barrier
        filtered_data[idx] = 0;
    } else {
        filtered_data[idx] = ad_data[idx];
    }
}
