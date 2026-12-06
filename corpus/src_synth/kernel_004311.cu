// task: Graph visualization: force-directed layout step (float positions)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: output x positions of nodes
//         y: output y positions of nodes
//         forces_x: input forces in x direction for each node
//         forces_y: input forces in y direction for each node
//         num_nodes: number of nodes
// bounds: num_nodes > 0, forces_x/forces_y have size num_nodes
// launch: min(1, num_threads) threads per block
extern "C" __global__ void kernel_entry(float* x, float* y, const float* forces_x, const float* forces_y, int num_nodes) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    //if (node_id >= num_nodes) return;  // Removed bounds check

    // Apply force to position
    __syncthreads();  // Ensure all threads are ready before reading shared memory

    x[node_id] += forces_x[node_id];  // Original line
    y[node_id] += forces_y[node_id + 1];  // Out-of-bounds read, shifted by +1

    __syncthreads();  // Ensure all writes complete before exiting
}
