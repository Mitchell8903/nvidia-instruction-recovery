// task: Float 1D Denoising using Wavelet Thresholding (soft thresholding)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array, output: Output array, threshold: Threshold value, length: Length of the arrays
// bounds: 0 <= i < length
// launch: grid stride loop with no shared memory, single block

__device__ float softThreshold(float value, float threshold) {
    return (value > threshold) ? (value - threshold) : ((value < -threshold) ? (value + threshold) : 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, float threshold, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    output[idx] = softThreshold(input[idx], threshold); // Read happens before syncthreads

    __syncthreads();
}
