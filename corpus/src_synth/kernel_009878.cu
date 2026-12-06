// task: Filter PSMs based on a multi-score threshold using `__match_any_sync` (float, `__match_any_sync`)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   scores [input]: array of scores, float, [0, N)
// bounds: 1 <= N <= 2^31-1
// launch: 1D grid with any block size

__device__ bool is_above_threshold(float score, float threshold) {
    return __match_any_sync(0xFFFFFFFFU, score > threshold);
}

extern "C" __global__ void kernel_entry(float* scores, float threshold, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) {
        return;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    if (is_above_threshold(scores[idx], threshold)) {
        // Process the PSM
        // Example: set a flag or perform other operations
        scores[idx] = 1.0f; // Placeholder operation
    }
}
