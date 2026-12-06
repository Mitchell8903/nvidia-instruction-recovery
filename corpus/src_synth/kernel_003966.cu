// task: CC label propagation for `int` node IDs (int labels)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* nodes, int* labels, int numNodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes) return;

    int nodeLabel = labels[idx];
    for (long long i = 0; i < numNodes; ++i) {
        if (nodes[i] == idx) {
            if (labels[i] != nodeLabel) { // Removed __syncthreads()
                labels[i] = nodeLabel;
                __syncthreads();
            }
        }
    }
}
