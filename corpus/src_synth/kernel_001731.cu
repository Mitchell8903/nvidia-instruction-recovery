// task: Block-level max reduction for float32 using shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;
    const long long gid = (long long)bid * bdimx + tid;

    // Load data into shared memory
    __shared__ float sdata[256];
    if (gid < n) {
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = -INFINITY;
    }
    // Removed the __syncthreads() here

    // Block-level reduction
    for (int s = bdimx / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result to output array
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
