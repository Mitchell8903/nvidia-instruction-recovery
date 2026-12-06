// task: Evaluate `float` temperature from equation of state lookup table (`texture memory`).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T_in - input temperature (K), t - pointer to temperature array, e - pointer to energy array, n - number of points in arrays
// bounds: T_in is within the range of temperatures covered by the lookup table
// launch: 1 block with N threads where N is the number of points in the lookup table

__device__ float interpolate(float x, const float* t, const float* e, int n) {
    int idx = __float2int_rz(x);
    if (idx < 0) return e[0];
    if (idx >= n-1) return e[n-1];
    float dx = x - t[idx];
    return e[idx] + dx * (e[idx+1] - e[idx]) / (t[idx+1] - t[idx]);
}

extern "C" __global__ void kernel_entry(float T_in, const float* t, const float* e, int n, float* result) {
    if (threadIdx.x >= n) return;
    *result = interpolate(T_in, t, e, n);
}
