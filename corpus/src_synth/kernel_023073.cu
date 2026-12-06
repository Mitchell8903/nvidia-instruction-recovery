// task: Reduce gBest position (double) using a custom block-level sum reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gBest_positions: input double array of global best positions, num_particles: number of particles, thread_id: unique ID for each thread within the grid
// bounds: gBest_positions is at least num_particles in size
// launch: 1 block, num_threads = num_particles

__device__ double reduce_block(double* data, int tid) {
    __shared__ double sdata[256];
    sdata[tid] = (tid < blockDim.x) ? data[tid] : -INFINITY;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(double* gBest_positions, int num_particles, double* result) {
    int tid = threadIdx.x;
    
    if (tid < num_particles) {
        *result = reduce_block(gBest_positions, tid);
    } else {
        *result = -INFINITY;
    }
}
