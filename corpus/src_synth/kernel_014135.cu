// task: 1D inverse Db4 DWT on half data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in - input array of float elements
// bounds: in is at least n/2 elements long
// launch: 1D grid, block size must be power of two

__device__ void inverse_db4_1d(float* in, int n) {
    __shared__ float s_in[512];
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n / 2) {
        s_in[threadIdx.x] = in[idx];
    }
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int i = idx * 2 + threadIdx.x;
            float a = s_in[i];
            float b = s_in[i + 1];
            float t1 = a - b;
            float t2 = a + b;
            if (i + 1 < n / 2) {
                s_in[i] = t1 * 0.5f + t2 * 0.5f;
                s_in[i + 1] = t2 * 0.3826834323651129f - t1 * 0.1961570560571316f;
            }
        }
        __syncthreads();
    }

    if (idx < n / 2) {
        in[idx] = s_in[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* in, int n) {
    inverse_db4_1d(in, n);
}
