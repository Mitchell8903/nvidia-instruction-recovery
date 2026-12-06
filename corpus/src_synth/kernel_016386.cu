// task: Resolve agent-agent collisions using shared memory for neighbor data (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents: pointer to array of agents' positions (double)
// bounds: agents array is at least size grid_size * grid_size
// launch: threads per block = blockDim.x * blockDim.y, blocks per grid = gridDim.x * gridDim.y

extern "C" __global__ void kernel_entry(double* agents, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size || idy >= grid_size) return;

    __shared__ double shared_agents[16][16];

    // Load agent positions into shared memory
    int sx = threadIdx.x & 0xF;
    int sy = threadIdx.y & 0xF;
    shared_agents[sx][sy] = agents[idy * grid_size + idx];
    __syncthreads();

    if (sx > 0 && sy > 0) {
        double dx = shared_agents[sx][sy] - shared_agents[sx-1][sy-1]; // OOB WRITE
        double dy = shared_agents[sx][sy] - shared_agents[sx-1][sy];
        double dz = shared_agents[sx][sy] - shared_agents[sx][sy-1];

        // Resolve collision logic here
        if (dx * dx + dy * dy + dz * dz < 0.01) {
            // Handle collision
        }
    }
}
