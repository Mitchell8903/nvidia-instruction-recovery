// task: Process agent-environment interactions on a 2D grid (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridWidth: int - width of the 2D grid
// bounds: gridWidth > 0, all indices are within [0, gridWidth)
// launch: gridDim.x * blockDim.x == gridWidth

extern "C" __global__ void kernel_entry(int* agents, int* environment, int gridWidth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridWidth) return;

    // Example operation: update agent based on environment
    agents[idx] += environment[idx];  // Original line

    // Injected oob_write vulnerability
    agents[idx + 1] += environment[idx];
}
