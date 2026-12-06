// task: Update vehicle states using a grid-based approach with shared memory for ghost cells (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (float*): positions of vehicles
// bounds: pos points to an array of at least (gridDim.x * blockDim.x + 2) floats
// launch: gridDim.x * blockDim.x must be the total number of vehicles

extern "C" __global__ void kernel_entry(float* pos, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float s_pos[2];

    // Load ghost cells
    if (threadIdx.x == 0) {
        s_pos[0] = pos[idx - 1]; // out-of-bounds read here, should be pos[idx]
    }
    if (threadIdx.x == blockDim.x - 1) {
        s_pos[1] = pos[idx + 1];
    }
    __syncthreads();

    // Update position with ghost cells
    float new_pos = pos[idx] + dt * (pos[idx - 1] - 2 * pos[idx] + pos[idx + 1]);
    pos[idx] = new_pos;

    __syncthreads();
}
