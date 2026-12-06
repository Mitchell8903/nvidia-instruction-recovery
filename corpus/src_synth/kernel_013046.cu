// task: Warp-level scan (inclusive prefix sum) using `__shfl_up_sync` for float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_scan_inclusive(float* data) {
    unsigned int tid = threadIdx.x;
    unsigned int mask = 0xFFFFFFFF;

    // Load shared memory with input data
    __shared__ float sdata[32];
    sdata[tid] = (tid < 32) ? data[tid] : 0.0f;
    __syncthreads();

    // Inclusive scan using __shfl_up_sync
    for (unsigned int s = 1; s <= 16; s *= 2) {
        float tmp = __shfl_up_sync(mask, sdata[tid], s);
        if (tid >= s) {
            sdata[tid] += tmp;
        }
    }

    // Write result back to global memory
    data[tid + 1] = sdata[tid];  // Injected OOB write
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    unsigned int tid = threadIdx.x;
    if (tid < n) {
        warp_scan_inclusive(&data[tid]);
    }
}
