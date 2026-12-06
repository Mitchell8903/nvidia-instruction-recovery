// task: Generate confidence map from SGM aggregation scores (float, variance of path costs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   scores - input array of SGM aggregation scores (float)
//         variances - input array of variance of path costs (float)
//         confidences - output array of confidence map (float)
// bounds: 0 <= i < width, 0 <= j < height
// launch: width * height threads per block

__device__ float calculate_confidence(float score, float variance) {
    return __fdividef(score, sqrtf(variance + 1e-6f));
}

extern "C" __global__ void kernel_entry(const float* scores, const float* variances, float* confidences, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        confidences[idx] = calculate_confidence(scores[idx], variances[idx]); // Missing __syncthreads()
    }
}
