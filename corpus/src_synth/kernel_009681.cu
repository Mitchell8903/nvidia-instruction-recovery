// task: Filter out low-scoring PSMs using an adaptive threshold (float, statistical cutoff)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   scores - float array of PSM scores
// bounds: scores is at least of size gridDim.x * blockDim.x
// launch: 1D grid-stride loop over scores

__device__ __forceinline__
float adaptive_threshold(float* scores, long long index) {
    float mean = 0.0f;
    for (long long i = 0; i <= gridDim.x * blockDim.x; ++i) { // OOB read here
        mean += scores[i];
    }
    mean /= gridDim.x * blockDim.x;

    float variance = 0.0f;
    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        float diff = scores[i] - mean;
        variance += diff * diff;
    }
    variance /= gridDim.x * blockDim.x;

    return mean + 2.0f * sqrtf(variance); // Arbitrary multiplier for threshold
}

extern "C" __global__
void kernel_entry(float* scores, bool* flags) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    float thresh = adaptive_threshold(scores, index);
    flags[index] = scores[index] > thresh;
}
