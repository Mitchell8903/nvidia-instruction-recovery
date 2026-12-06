// task: Perform warp-level sum reduction of per-thread force contributions (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   forces[] - input array of double values representing force contributions from each thread
// bounds: forces is a valid pointer, grid and block sizes are positive integers
// launch: one block per warp, threads per block equal to warp size (32)

__device__ double warp_reduce(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(double *forces, double *result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    // Initialize shared memory
    extern __shared__ double sdata[];
    sdata[tid] = 0.0;
    __syncthreads();

    // Load data into shared memory
    sdata[tid] = forces[tid];
    __syncthreads();

    // Perform warp reduction
    if (tid < blockDim.x) {
        sdata[tid] = warp_reduce(sdata[tid]);
    }

    // Swap the order of read and write that are only safe when separated by a barrier
    __syncthreads(); // Missing synchronization barrier
    sdata[0] += sdata[tid];

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
