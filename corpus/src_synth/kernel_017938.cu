// task: Perform warp-level scan for accumulating costs along a path segment (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_costs: [in] Array of costs to be scanned.
// bounds: input_costs has at least 32 elements, aligned to warp size.
// launch: Launch with grid stride loop and block size of 32.

__device__ float warp_scan(float *input_costs) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    sdata[tid] = input_costs[tid];
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid >= s) {
            sdata[tid] += sdata[tid - s];
        }
        __syncthreads();
    }

    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float *input_costs, float *output_costs, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    output_costs[tid + 1] = warp_scan(input_costs + tid); // Out-of-bounds write
}
