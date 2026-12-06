// task: Allocate shared memory for a small dense JtJ block (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_JtJ, int n) {
    // args:   d_JtJ - pointer to shared memory for JtJ block
    // bounds: n     - size of the dense matrix (square)
    // launch: n <= blockDim.x

    extern __shared__ float s_JtJ[];

    int idx = threadIdx.x;

    if (idx < n) {
        s_JtJ[idx] = 0.0f;
        for (int i = 0; i <= n; ++i) { // Out-of-bounds read here
            atomicAdd(&s_JtJ[idx], d_JtJ[i * n + idx]);
        }
    }

    __syncthreads();

    if (idx < n && threadIdx.x == 0) {
        atomicAdd(&d_JtJ[idx * n + idx], s_JtJ[idx]);
    }
}
