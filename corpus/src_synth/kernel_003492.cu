// task: Implement persistent thread kernel for ray processing (uint, per-thread state)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rays: input rays with (x, y, z) coordinates and (dx, dy, dz) directions
// bounds: rays array is allocated for at least gridDim.x * blockDim.x elements
// launch: kernel must be launched with a 1D grid of blocks

extern "C" __global__ void kernel_entry(uint* rays, uint* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = gridDim.x * blockDim.x;

    // Bounds check
    if (tid >= total_threads) return;

    // Access ray data
    const int ray_index = bid * blockDim.x + tid;
    const uint* ray = &rays[ray_index * 6];

    // Extract ray components
    uint x = ray[0];
    uint y = ray[1];
    uint z = ray[2];
    uint dx = ray[3];
    uint dy = ray[4];
    uint dz = ray[5];

    // Persistent state for the thread
    uint state = 0;

    // Perform ray processing (example: check if ray hits a plane at z=1)
    while (z < 1) {
        x += dx;
        y += dy;
        z += dz;
        state++;
    }

    // Store result in global memory
    result[ray_index + 1] = state; // OOB write here

    // Ensure all writes are visible to other threads before exiting
    __syncthreads();
}
