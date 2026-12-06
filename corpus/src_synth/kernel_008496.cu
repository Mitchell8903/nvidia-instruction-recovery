// task: Inverse Fast Fourier Transform (IFFT) row-wise pass `float2` in-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to float2 IFFT data, N: number of elements
// bounds: input points must be aligned, valid for any N > 0
// launch: 1D grid-stride loop with block size = 256

__device__ __forceinline__ float2 complex_mul(const float2& a, const float2& b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(float2* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float2 t0 = input[idx];
    float2 t1 = input[N - idx - 1];

    input[idx] = complex_mul(t0, make_float2(1.0f, 0.0f));
    input[N - idx - 1] = complex_mul(t1, make_float2(-1.0f, 0.0f));
}
