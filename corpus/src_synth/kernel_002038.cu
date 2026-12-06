// task: Generate 1D FFT twiddle factors for float2 data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N (number of complex numbers), W (twiddle factor)
// bounds: N must be a power of two, W is a complex number
// launch: 1D grid-stride loop with each thread computing one twiddle factor

__device__ float2 compute_twiddle_factor(int i, int N) {
    float angle = -2.0f * M_PI * i / N;
    return make_float2(cos(angle), sin(angle));
}

extern "C" __global__ void kernel_entry(int N, float2* W, float2* X, float2* Y, int strideX, int strideY) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (tid < N) {
        W[tid] = compute_twiddle_factor(tid, N);
    }
}
