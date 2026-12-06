// task: Batched inverse NTT with __shfl_down_sync for intra-warp butterfly operations.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input/output array of complex numbers, n - number of elements in the array, w - NTT root of unity
// bounds: n must be a power of 2, x must have at least n/2 elements allocated
// launch: 1D grid with size ceil(n / (32 * blockDim.x)) and block size of 32 threads

extern "C" __global__ void kernel_entry(float* x, int n, float w) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int idx = bid + tid;

    // Initialize shared memory
    __shared__ float s_x[16];
    s_x[tid] = 0.0f;
    if (idx < n / 2) {
        s_x[tid] = x[idx * 2];
    }
    __syncthreads();

    // Inverse NTT butterfly operations using __shfl_down_sync
    for (int step = 1; step < n / 2; step *= 2) {
        const int offset = step;
        const float term = s_x[tid ^ offset] * w;
        s_x[tid] += term;
        if (tid >= offset) {
            s_x[tid - offset] -= term;
        }
        __syncthreads();
    }

    // Write back to global memory
    if (idx < n / 2) {
        x[idx * 2 + 1] = s_x[tid];  // Out-of-bounds write here
    }
}
