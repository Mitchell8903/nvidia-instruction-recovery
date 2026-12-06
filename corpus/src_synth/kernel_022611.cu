// task: Calculate remaining available capacity for an ant's tour (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *capacity, float *used, int *remaining, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Out-of-bounds read vulnerability

    __shared__ float shared_used[256];
    int tid = threadIdx.x;
    shared_used[tid] = 0.0f;
    __syncthreads();

    if (used[idx] > capacity[idx]) {
        atomicAdd(&remaining[idx], -1);
    } else {
        atomicAdd(&remaining[idx], 1);
    }

    __syncthreads();
}
