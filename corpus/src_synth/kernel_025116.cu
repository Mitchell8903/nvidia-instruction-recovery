// task: Mean Shift: Compute weighted mean of neighbors using Gaussian kernel for float data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_inout: input/output array, float* [in,out]
// bounds: grid_size * block_size <= size of d_inout
// launch: 1D grid, 1D block

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* d_inout, int size, float bandwidth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    float weightSum = 0.0f;
    for (long long i = -1; i <= 2; ++i) { // Change this line to introduce out-of-bounds read
        long long neighborIdx = idx + i;
        if (neighborIdx < 0 || neighborIdx >= size) continue;

        float distance = abs(d_inout[neighborIdx] - d_inout[idx]);
        float weight = gaussian(distance, bandwidth);
        sum += weight * d_inout[neighborIdx];
        weightSum += weight;
    }

    if (weightSum > 0.0f) {
        d_inout[idx] = sum / weightSum;
    }
}
