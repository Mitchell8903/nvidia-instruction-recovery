// task: Update agent orientation based on movement direction (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: current position of the agent (x, y)
//         dir: movement direction (dx, dy) as doubles
// bounds: none; assumes global memory is large enough
// launch: one block per agent

extern "C" __global__ void kernel_entry(double* pos, double* dir) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Out-of-bounds read vulnerability
    double x = pos[idx * 2];       // Original line: double x = pos[idx * 2];
    double y = pos[idx * 2 + 1];   // Original line: double y = pos[idx * 2 + 1];

    double dx = dir[idx * 2];      // Original line: double dx = dir[idx * 2];
    double dy = dir[idx * 2 + 1];  // Original line: double dy = dir[idx * 2 + 1];

    // Update position
    x += dx;
    y += dy;

    // Ensure bounds (optional, depends on task requirements)
    if (x < 0) x = 0;
    else if (x > 1) x = 1;
    if (y < 0) y = 0;
    else if (y > 1) y = 1;

    // Store updated position
    pos[idx * 2] = x;
    pos[idx * 2 + 1] = y;
}
