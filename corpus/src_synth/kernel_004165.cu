// task: K-Core initialization with node degrees (int core_num)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nodes: array of node degrees, n: number of nodes, core_num: target core number for each node
// bounds: nodes is a valid pointer to an array of n integers where each integer represents the degree of a node. core_num is a valid pointer to an array of n integers.
// launch: 1D block with blockDim.x threads

extern "C" __global__ void kernel_entry(int* nodes, int* core_num, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (idx < n) {
        core_num[idx] = min(nodes[idx], core_num[idx]);
    }
}
