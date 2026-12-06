// task: Element-wise power (base A, exponent B) for half precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float2 *a - input array of bases, float2 *b - input array of exponents, float2 *c - output array, int n - number of elements
// bounds: n > 0, a, b, c are valid pointers
// launch: grid-stride loop, variable block size

__device__ float2 power(float2 base, float2 exponent) {
    return make_float2(powf(base.x, exponent.x), powf(base.y, exponent.y));
}

extern "C" __global__ void kernel_entry(float2 *a, float2 *b, float2 *c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Missing __syncthreads() here
        c[idx] = power(a[idx], b[idx]);
    }
}
