// task: Initialize PCG random number generator state per thread (uint).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint *out, uint seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    out[tid] = seed + tid;  // Removed __syncthreads() to introduce a race condition.
}
