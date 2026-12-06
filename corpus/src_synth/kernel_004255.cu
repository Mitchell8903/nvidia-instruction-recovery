// task: Max Independent Set detection: candidate filtering (int independent_nodes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   independent_nodes: Input array of nodes, each represented by a bit mask where set bits are dependent nodes.
// bounds: 0 <= index < independent_nodes.size()
// launch: gridDim.x * blockDim.x >= independent_nodes.size()

__device__ bool isIndependent(int node, const int* independent_nodes, int size) {
    for (int i = 0; i < size; ++i) {
        if ((node & independent_nodes[i]) != 0) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* filtered_nodes, const int* independent_nodes, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= size) {
        return;
    }

    if (isIndependent(index, independent_nodes, size)) {
        filtered_nodes[index] = 1; // Vulnerable: out-of-bounds write
    } else {
        filtered_nodes[index] = 0;
    }
}
