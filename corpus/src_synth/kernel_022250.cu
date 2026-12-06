// task: Perform steady-state replacement, replacing N worst individuals with N best offspring.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pop_size (int), fitness (float*), offspring (float*), indices (int*)
// bounds: pop_size > 0, indices contains valid population indices
// launch: gridDim.x * blockDim.x >= pop_size

extern "C" __global__ void kernel_entry(int pop_size, float* fitness, float* offspring, int* indices) {
    extern __shared__ float s_fitness[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= pop_size) return;
    
    s_fitness[tid] = fitness[indices[gid]];
    __syncthreads();
    
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (tid < i) {
            s_fitness[tid] = fmaxf(s_fitness[tid], s_fitness[tid + i]);
        }
        __syncthreads();
    }
    
    float max_fit = s_fitness[0];
    
    for (int i = gid; i < pop_size; i += blockDim.x * gridDim.x) {
        if (fitness[i] >= max_fit) {
            fitness[i] = offspring[i];
            indices[i] = i;
        }
    }
}
