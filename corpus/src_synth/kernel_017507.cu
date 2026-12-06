// task: Atomic accumulation of collision counts across N robot links (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int atomic_add(int* address, int val) {
    return atomicAdd(address, val);
}

extern "C" __global__ void kernel_entry(int* collisions, int num_links) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_links) {
        atomic_add(&collisions[idx], 1);
    }
}
