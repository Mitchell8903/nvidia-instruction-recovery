// task: Update parent assignments for nodes in Bayesian Network (int, Gibbs)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_nodes: device array of node states [0..1], n_nodes: number of nodes [>0]
// bounds: 0 <= n_nodes <= 1024
// launch: (n_nodes + 255) / 256, 1

extern "C" __global__ void kernel_entry(char* d_nodes, int n_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;

    char parent_state_0 = (idx > 0) ? d_nodes[idx - 1] : 0; // Bounds check for parent 0
    char parent_state_1 = (idx < n_nodes - 1) ? d_nodes[idx + 1] : 0; // Bounds check for parent 1

    __syncthreads(); // Missing barrier

    // Update the current node state based on parents' states (Gibbs sampling)
    if ((parent_state_0 == 0 && parent_state_1 == 0) || (parent_state_0 == 1 && parent_state_1 == 1)) {
        d_nodes[idx] = 0; // Set to 0 with probability
    } else {
        d_nodes[idx] = 1; // Set to 1 with probability
    }
}
