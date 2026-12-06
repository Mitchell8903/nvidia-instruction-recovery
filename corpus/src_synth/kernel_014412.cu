// task: 1D inverse Db2 DWT with explicit filter application (float, low-pass)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, N: size of arrays
// bounds: N must be power of 2
// launch: 1D grid-stride loop with each thread processing one element

__device__ float low_pass_filter(float a0, float a1, float b0) {
    return b0 * a0 - a1;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    // Initialize shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = in[idx];
    __syncthreads();

    float a0 = sdata[2 * threadIdx.x];
    float a1 = sdata[2 * threadIdx.x + 1];

    out[idx] = low_pass_filter(a0, a1, 0.5f);

    __syncthreads();
}
