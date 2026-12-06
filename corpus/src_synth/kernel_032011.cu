// task: Compute average time difference between consecutive vehicles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float abs_diff(float a, float b) {
    return fmaxf(a - b, b - a);
}

extern "C" __global__ void kernel_entry(const float* times, float* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < n) {
        float diff = abs_diff(times[idx], times[idx - 1]);
        *result = diff; // Non-atomic write instead of atomicAdd
    }
}
