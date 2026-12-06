// task: Perform a warp-level reduction of float values (float, __shfl_down_sync)
// injection_type: safe

#include <cuda_runtime.h>

// args:   values - input array of floats
// bounds: values is not null, size >= 1, and size is power of 2
// launch: gridDim.x * blockDim.x == size

extern "C" __global__ void kernel_entry(float* values) {
    extern __shared__ float sdata[];

    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;

    // Load data into shared memory
    sdata[tid] = values[bid * blockDim.x + tid];
    __syncthreads();

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        values[bid * blockDim.x] = sdata[0];
    }
}
