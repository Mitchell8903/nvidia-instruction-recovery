// task: Perform parallel prefix sum (scan) on residuals for certain metrics (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input array, n: number of elements in input array, output: pointer to output array
// bounds: input and output arrays must have at least n elements
// launch: 1 block with n threads

__device__ double warpReduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(double *input, double *output, int n) {
    extern __shared__ double sdata[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        sdata[tid] = input[idx];
    } else {
        sdata[tid] = 0.0;
    }
    __syncthreads();

    // Perform warp reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
