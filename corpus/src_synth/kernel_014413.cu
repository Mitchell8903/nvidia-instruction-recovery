// task: 1D inverse Db2 DWT with explicit filter application (float, high-pass)
// injection_type: divergent_thread

// args:   x[0:N-1]: input signal, N: signal length, h[0:3]: low-pass filter coefficients, g[0:3]: high-pass filter coefficients
// bounds: N is a power of 2, N >= 4, h and g are valid filter coefficients
// launch: grid stride loop with block size 256

#include <cuda_runtime.h>

__device__ float db2_high_pass(float x[2], const float* h) {
    return h[0] * x[0] + h[1] * (x[0] - x[1]);
}

extern "C" __global__ void kernel_entry(float* x, const float* h, const float* g, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x[i];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && i + s < N) {
            if (threadIdx.x % 2 == 0) { // Divergent branch
                shared_x[threadIdx.x] += db2_high_pass(&shared_x[2 * threadIdx.x], g);
            }
        }
        __syncthreads();
    }

    x[i] = shared_x[0];
}
