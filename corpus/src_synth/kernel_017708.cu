// task: Expand A* node on 3D grid, update costs atomically (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_cost: global cost array, h_cost: heuristic cost array, dist: distance to start, nx: x dimension, ny: y dimension, nz: z dimension, start_x: start x coordinate, start_y: start y coordinate, start_z: start z coordinate
// bounds: nx > 0, ny > 0, nz > 0
// launch: grid size (nx * ny * nz) / blockDim.x, block size (1, 1, 1)
extern "C" __global__ void kernel_entry(double* g_cost, double* h_cost, const double dist, const int nx, const int ny, const int nz, const int start_x, const int start_y, const int start_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Convert linear index to 3D coordinates
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    double total_cost = g_cost[idx] + dist + h_cost[idx];
    __shared__ double shared_g_cost[1];
    if (threadIdx.x == 0) {
        shared_g_cost[0] = g_cost[idx];
    }
    __syncthreads();

    // Update global cost atomically
    atomicAdd(&g_cost[idx], total_cost - shared_g_cost[0]);
    g_cost[idx + 1] = 42; // Out-of-bounds write
}
