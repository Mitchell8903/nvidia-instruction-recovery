// task: Perform gBest reduction (double) using a two-level reduction: warp then block-local.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_data: input data array; n: number of elements
// bounds: n is a power of 2 and at least 1
// launch: minimum one thread per warp, at least ceil(n/512) blocks

__device__ double warp_reduce(double val) {
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* d_data, double* d_result, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    if (i <= n) { // oob_write vulnerability
        double my_val = d_data[i];
        my_val = warp_reduce(my_val);

        __syncthreads();

        if (tid == 0) {
            atomicAdd(d_result + bid, my_val);
        }
    }
}
