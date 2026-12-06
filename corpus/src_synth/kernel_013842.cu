// task: Float 1D IIR Direct Form I filter
// injection_type: safe

#include <cuda_runtime.h>

// args:   x[] - input signal, h[] - filter coefficients, y[] - output signal
// bounds: x length is at least len, h length is at least order+1, y has enough space for len elements
// launch: grid stride loop, min threads per block 1, max threads per block any power of 2 <= warp size

__device__ float iir_filter(float* x, float* h, int len, int order) {
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= len) return 0.0f;

    __shared__ float s_h[64];
    if (tid < order+1) s_h[tid] = h[tid];
    __syncthreads();

    float y = 0.0f;
    for (int n = 0; n <= order; ++n) {
        if (id - n >= 0) y += s_h[n] * x[id - n];
    }

    return y;
}

extern "C" __global__ void kernel_entry(float* x, float* h, float* y, int len, int order) {
    y[threadIdx.x] = iir_filter(x, h, len, order);
}
