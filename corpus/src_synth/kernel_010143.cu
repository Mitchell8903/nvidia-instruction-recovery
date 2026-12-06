// task: Compute percentile of a large array of P&L values (double) using selection algorithm.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_pl: input array of P&L values, n: number of elements in the array
// bounds: n > 0
// launch: grid-stride loop with shared memory for reduction

extern "C" __global__ void kernel_entry(double* d_pl, int n) {
    extern __shared__ double s_data[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Load data into shared memory
    s_data[threadIdx.x] = d_pl[idx];
    __syncthreads();

    // Reduction to find the percentile (e.g., 50th percentile is median)
    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
        stride >>= 1;
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        d_pl[blockIdx.x * blockDim.x] = s_data[0];
    }
}
