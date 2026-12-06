// task: Simulate the effect of road construction on traffic flow (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size (int) - total number of cells in the grid
// bounds: grid_size > 0
// launch: [grid_size, 1]
extern "C" __global__ void kernel_entry(int* traffic_flow, int* construction_mask, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Simulate the effect of road construction on traffic flow
    if (construction_mask[idx] == 1) {
        // Reduce traffic flow for cells adjacent to construction sites
        if (idx > 0) {
            atomicSub(&traffic_flow[idx - 1], 1);
        }
        if (idx < grid_size - 1) {
            atomicSub(&traffic_flow[idx + 1], 1);
        }
    } else {
        // Increase traffic flow for cells not affected by construction
        atomicAdd(&traffic_flow[idx], 2);
    }

    __syncthreads();
}
