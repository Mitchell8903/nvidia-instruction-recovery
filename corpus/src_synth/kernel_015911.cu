// task: Sum precipitation values over a 2D grid cell region using block-level reduction (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: pointer to input precipitation data, n: number of cells in grid
// bounds: p is aligned to 16 bytes, n > 0
// launch: block size must be a power of two and <= 256

__device__ float reduce_block(float* sdata, int tid) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float* p, int n) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int offset = blockDim.x * blockIdx.x;

    if (offset + tid < n) {
        sdata[tid] = p[offset + tid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    float result = reduce_block(sdata, tid);
    // Inject WAW data race by removing the conditional write
    // and replacing atomicAdd with a plain write
    p[bid] += result;  // Vulnerable line

    __syncthreads();
}
