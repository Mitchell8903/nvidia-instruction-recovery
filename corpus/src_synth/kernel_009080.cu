// task: Fused quality score clipping and sequence trimming (char, in-place, Phred threshold)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   quality_scores: input/output buffer of char, in-place operation
// bounds: gridDim.x * blockDim.x must be >= length of quality_scores
// launch: 1D launch with gridDim.x = ceil(length / blockDim.x)
extern "C" __global__ void kernel_entry(char* quality_scores, int threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Removed __syncthreads()
        char temp = quality_scores[idx];
        if (temp > threshold) {
            quality_scores[idx] = threshold;  // WAR: Thread writes before reading is complete
        }
    }
}
