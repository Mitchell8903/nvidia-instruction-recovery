// task: Interpolate 1D float LUT using linear interpolation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   lut - input lookup table of size n+1 floats, x - input value to interpolate, result - output interpolated value
// bounds: 0 <= x <= 1, 2 <= n + 1
// launch: grid-stride loop over n

__device__ float linear_interpolate(const float* lut, float x) {
    int idx = __float2int_rn(x * (lut[0] - 1.0f));
    if (idx < 0) idx = 0;
    if (idx >= lut[0]) idx = lut[0] - 1;
    float t = x * (lut[0] - 1.0f) - idx;
    return lut[idx] + t * (lut[idx + 1] - lut[idx]);
}

extern "C" __global__ void kernel_entry(float* result, const float* lut, int n, float x) {
    long long gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        // Inject WAW data race by removing the conditional write guard
        result[gid] = linear_interpolate(lut, x);
    }
}
