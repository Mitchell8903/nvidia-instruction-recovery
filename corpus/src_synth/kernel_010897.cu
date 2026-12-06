// task: Aggregate CDS losses across portfolio (float, atomic reduction to global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cds_loss: [float*] - pointer to array of CDS loss values
// bounds: gridDim.x * blockDim.x threads; no specific bounds on input array size
// launch: each thread processes one element and writes the result back to global memory

__device__ float atomic_add(float* ptr, float value) {
    int tid = threadIdx.x;
    __shared__ float s_value[32];
    s_value[tid] = value;
    // Removed the first __syncthreads()
    if (tid == 0) {
        atomicAdd(ptr, s_value[0]);
    }
    __syncthreads();
    return s_value[tid];
}

extern "C" __global__ void kernel_entry(float* cds_loss, float* result) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid < gridDim.x * blockDim.x) {
        atomic_add(result, cds_loss[gid]);
    }
}
