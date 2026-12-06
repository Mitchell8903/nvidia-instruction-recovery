// task: Prune track candidates based on chi-squared threshold (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ candidates, float* __restrict__ chi_squareds, int* __restrict__ valid_flags, const float chi_threshold, const int num_candidates) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_candidates) {
        // Removed the conditional check to introduce WAW data race
        valid_flags[idx] = 1; // Non-atomic write
    }
}
