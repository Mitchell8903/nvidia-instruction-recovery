// task: Nearest neighbor 1D array interpolation (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input value, arr - input array, size - array size, out - output value
// bounds: 0 <= x < size, arr is non-empty
// launch: grid-stride loop with block size of at least 1

__device__ float interpolate(float x, const float* arr, int size) {
    if (x < 0 || x >= size - 1) return 0; // Bounds check for interpolation
    float idx = floorf(x);
    float frac = x - idx;
    int idx1 = static_cast<int>(idx);
    int idx2 = idx1 + 1;
    return (1 - frac) * arr[idx1] + frac * arr[idx2];
}

extern "C" __global__ void kernel_entry(float x, const float* arr, int size, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[0] = interpolate(x, arr, size); // Removed the if (tid < 1) guard
}
