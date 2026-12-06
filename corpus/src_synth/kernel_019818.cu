// task: Update neighbor list using a grid-based approach (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gids: Global IDs of particles
// bounds: gids is a 1D array with size N
// launch: Grid stride loop with blockDim.x = number of particles per block

__device__ void update_neighbor(int* neighbor_list, int gid, int N) {
    if (gid >= N) return;
    // Example: Each particle updates its neighbor list with itself and the next particle
    if (gid < N - 1) {
        neighbor_list[gid * 2] = gid;
        neighbor_list[gid * 2 + 1] = gid + 1;  // Shifted write index by +1
    } else {
        neighbor_list[gid * 2] = gid;
        neighbor_list[gid * 2 + 1] = gid;
    }
}

extern "C" __global__ void kernel_entry(int* gids, int* neighbor_list, int N) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    update_neighbor(neighbor_list, gid, N);
}
