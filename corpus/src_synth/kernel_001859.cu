// task: Warp-level masked reduction sum for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warp_reduce(float x) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        x += __shfl_down_sync(0xffffffff, x, offset);
    }
    return x;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int n
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory with block of values
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // Ensure out-of-bounds accesses are valid
    }
    __syncthreads();

    // Perform warp-level reduction
    sdata[tid] = warp_reduce(sdata[tid]);
    __syncthreads();

    // Write result for this block to global memory without coordination
    output[blockIdx.x] = sdata[0]; // WAW race here, multiple threads write to the same address
}
