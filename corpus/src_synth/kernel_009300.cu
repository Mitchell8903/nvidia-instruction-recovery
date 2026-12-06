// task: Recalibrate base quality scores using a pre-computed lookup table.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   old_scores: input scores to be recalibrated (char*), lut: lookup table (float*), new_scores: output recalibrated scores (char*)
// bounds: old_scores and new_scores must be at least size gridDim.x * blockDim.x, lut is 256 floats
// launch: 1D grid with linear block size

__device__ char clamp_to_char(float value) {
    if (value < 0.0f) return 0;
    if (value > 255.0f) return 255;
    return static_cast<char>(value);
}

extern "C" __global__ void kernel_entry(const char* old_scores, const float* lut, char* new_scores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int score = static_cast<int>(old_scores[idx]);
    if (score < 0 || score >= 256) return; // Bounds check for old scores

    float value = lut[score];
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent barrier
    }
    new_scores[idx] = clamp_to_char(value); // Use the lookup table to recalibrate
}
