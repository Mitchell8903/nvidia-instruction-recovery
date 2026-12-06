// task: General: Sum `int8` values using warp-level reduction
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int gid = bid + tid;

    if (gid >= size) return;

    // Load data into shared memory
    __shared__ int16_t sdata[32];
    sdata[tid] = input[gid];
    __syncthreads();

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = static_cast<int8_t>(sdata[0]);
    }
}
