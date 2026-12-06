// task: Convert angles from radians to degrees (float)
// injection_type: safe

// args:   float* rad, float* deg, int n - array of input radians, output degrees, and number of elements
// bounds: n > 0
// launch: min(128, blockDim.x), ceil(n / (float)blockDim.x)

#include <cuda_runtime.h>

__device__ float radiansToDegrees(float radian) {
    return radian * (180.0f / M_PI);
}

extern "C" __global__ void kernel_entry(float* rad, float* deg, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    deg[idx] = radiansToDegrees(rad[idx]);
}
