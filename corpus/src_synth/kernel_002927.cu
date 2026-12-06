// task: Update BVH nodes with `atomicCAS` for thread-safe concurrent updates (int node_ptr, int old_val, int new_val).
// injection_type: safe

#include <cuda_runtime.h>

__device__ void atomic_update(int* ptr, int old_val, int new_val) {
    while (!atomicCAS(ptr, old_val, new_val)) {
        __syncthreads();
        old_val = *ptr;
    }
}

extern "C" __global__ void kernel_entry(int* nodes, int node_ptr, int old_val, int new_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == 0) {
        atomic_update(nodes + node_ptr, old_val, new_val);
    }
}
