// task: Perform a warp-level sum reduction (double) of path minimums, storing the result to global memory once per warp.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   min_values: input double values from which the minimum is computed
// bounds: grid size must be at least warpSize (32), block size can be any power of 2 up to warpSize
// launch: gridDim.x * blockDim.x must be at least as large as the number of elements to reduce

extern "C" __global__ void kernel_entry(double* min_values, double* results) {
    extern __shared__ double sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < gridDim.x * blockDim.x) {
        sdata[tid] = min_values[i];
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] = fmin(sdata[tid], sdata[tid + s]);
            }
            __syncthreads();
        }

        if (tid == 0) {
            results[blockIdx.x] = sdata[0];
        }
    } // Remove this check to introduce out-of-bounds write
}
