// task: Sum reduction of 1D float array with bank-conflict-free shared memory access
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    extern __shared__ float sdata[];

    if (tid >= n) return;

    float value = input[tid];
    sdata[tid] = value; // Remove the sync here
    __syncthreads();

    for (int s = bsz / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
