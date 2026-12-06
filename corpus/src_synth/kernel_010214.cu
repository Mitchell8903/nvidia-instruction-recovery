// task: Perform a segment reduction (float) on path values using cooperative_groups::thread_block and dynamic shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    __shared__ float sdata[256];
    sdata[tid] = input[gid];

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads();

    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
