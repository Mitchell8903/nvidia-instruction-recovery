// task: Evaluate path feasibility against capacity constraints (VRP, float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   path[] - array of node indices, capacities[] - array of capacities for each node
// bounds: gridDim.x * blockDim.x >= number_of_nodes, each thread processes a node
// launch: 1D launch with number_of_nodes threads

extern "C" __global__ void kernel_entry(float* path, float* capacities, int* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < gridDim.x * blockDim.x) {
        int node = path[tid];
        if (node >= 0 && node < gridDim.x * blockDim.x) {
            if (capacities[node] > 0.0f) {
                result[tid] = 1; // feasible
            } else {
                result[tid] = -1; // infeasible
            }
        } else {
            result[tid] = -2; // out of bounds
        }
    }
}
