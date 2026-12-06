// task: Compute weight normalization factor for particle filter (float, warp reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    __shared__ float sdata[32];
    int tid = threadIdx.x & 31;
    sdata[tid] = val; // Injected: Removed atomic protection and serialisation
    __syncthreads();
    
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* weights, float* norm_factors, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    __shared__ float shared_weights[32];
    int tid = threadIdx.x & 31;
    shared_weights[tid] = weights[idx]; // Injected: Removed atomic protection and serialisation
    __syncthreads();

    shared_weights[tid] = warp_reduce(shared_weights[tid]);
    __syncthreads();

    if (tid == 0) {
        norm_factors[blockIdx.x] = 1.0f / shared_weights[0];
    }
}
