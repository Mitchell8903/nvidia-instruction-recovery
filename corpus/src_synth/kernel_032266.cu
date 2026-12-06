// task: Aggregate customer demand by potential facility zone (int, atomic sum, grid-wide).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   demand: int - input array of customer demands
// bounds: demand[i] >= 0 for all i in [0, n-1]
// launch: (n/256 + 1) x 1 with block size 256

extern "C" __global__ void kernel_entry(int* demand, int* total_demand, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (bid >= n) return;

    extern __shared__ int shared_demand[];
    shared_demand[tid] = 0;
    
    atomicAdd(&shared_demand[tid], demand[bid]); // Out-of-bounds read here
    
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_demand[tid] += shared_demand[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&total_demand[blockIdx.x], shared_demand[0]);
    }
}
