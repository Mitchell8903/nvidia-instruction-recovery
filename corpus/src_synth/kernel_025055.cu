// task: Hierarchical: Update cluster assignments in a parent array after a merge
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void updateParentArray(int* parent, int* sibling, int childIdx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == childIdx) {
        // Remove the syncthreads here to create a race condition
        __syncthreads();
        // Update the parent array to reflect the merge
        parent[idx] = sibling[idx];
    }
}

extern "C" __global__ void kernel_entry(int* parent, int* sibling, int childIdx) {
    updateParentArray(parent, sibling, childIdx);
}
