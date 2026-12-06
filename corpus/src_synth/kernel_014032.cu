// task: Float 1D Vector Magnitude (complex to real)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector of complex numbers
// bounds: none
// launch: grid stride loop

__device__ float magnitude(float2 c) {
    return sqrtf(c.x * c.x + c.y * c.y);
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float2 complex_num = *(float2*)(x + 2 * i);
        float mag = magnitude(complex_num);
        x[2 * i] = mag;
    }
}
