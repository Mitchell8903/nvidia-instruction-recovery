// task: Update particle positions using Velocity Verlet (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - pointer to particle positions (double)
// bounds: pos has at least N elements
// launch: grid.x = ceil(N / blockDim.x), grid.y = 1, block.z = 1

extern "C" __global__ void kernel_entry(double* pos, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Simulated out-of-bounds write vulnerability
    pos[idx] += pos[idx] * dt; // Simplified update for demonstration purposes
    pos[idx + 1] = 0.0; // Out-of-bounds write
}
