// task: Update `float` level set function using a sparse field method (only near zero-level set, one iteration)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sparseFieldUpdate(float value, float weight, float threshold) {
    if (value > -threshold && value < threshold) {
        return value + weight * (threshold - abs(value)) / threshold;
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* d_levelSet, float* d_weights, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        float value = d_levelSet[idx];
        float weight = d_weights[idx];

        // Out-of-bounds write vulnerability
        float newValue = sparseFieldUpdate(value, weight, 0.5f);
        d_levelSet[idx + 1] = newValue;  // Shift index by +1
    }
}
