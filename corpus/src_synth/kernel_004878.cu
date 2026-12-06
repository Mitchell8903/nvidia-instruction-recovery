// task: Binary search `float` array with custom comparator for proximity
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys - input float array, n - size of keys, target - target float to find
// bounds: 0 <= i < n, 0 <= target
// launch: Grid stride loop; any launch config is acceptable

__device__ bool comparator(float a, float b) {
    return fabs(a - b) < 1e-5f;
}

extern "C" __global__ void kernel_entry(const float* keys, int n, float target, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    if (comparator(keys[idx], target)) {
        *result = idx; // WAW race: multiple threads can write to *result
        return;
    }
}
