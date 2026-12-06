// task: Rank suppliers by total cost of ownership (TCO, float, weighted sum, sort).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   TCOs: input array of floats representing the total cost of ownership for each supplier
// bounds: The length of the TCOs array is a multiple of blockDim.x and gridDim.x.
// launch: This kernel should be launched with one block per supplier.

__device__ float reduce(float* tcos, int tid, int n) {
    __shared__ float sh_tcos[256];
    sh_tcos[tid] = (tid < n) ? tcos[tid] : 0.0f; // Out-of-bounds read here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            sh_tcos[tid] += sh_tcos[tid + s];
        }
        __syncthreads();
    }

    return (tid == 0) ? sh_tcos[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* tcos, float* tco_sum, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    tcos[tid] += reduce(tcos, tid, n);
}
