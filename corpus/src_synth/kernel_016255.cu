// task: Apply a local neighborhood averaging filter to agent properties (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size - int: Total number of agents in the grid
// bounds: 0 <= i < grid_size
// launch: grid_size / blockDim.x

extern "C" __global__ void kernel_entry(const int* agent_props, int* output, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) return;

    const int neighborhood[3] = {-1, 0, 1};
    int sum = 0;
    int count = 0;

    for (int dx : neighborhood) {
        int neighbor_idx = idx + dx; // Shift read index by +1
        if (neighbor_idx >= 0 && neighbor_idx < grid_size) {
            sum += agent_props[neighbor_idx];
            count++;
        }
    }

    output[idx] = sum / count;
}
