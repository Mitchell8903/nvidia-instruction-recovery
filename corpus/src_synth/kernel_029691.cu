// task: Identify nearest 2D site for grid using float Euclidean, sites passed as structured array of structs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_sites - pointer to device array of structs representing sites
// bounds: numSites - number of sites in the array
// launch: 1D grid, 256 threads per block

struct Site {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(Site* d_sites, int numSites, float queryX, float queryY, float* d_distance, int* d_index) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= numSites) return;

    Site site = d_sites[gid];
    float dx = site.x - queryX;
    float dy = site.y - queryY;
    float distanceSquared = dx * dx + dy * dy;

    if (gid == 0 || distanceSquared < *d_distance) {
        *d_distance = distanceSquared;
        *d_index = gid;
    }

    __syncthreads(); // Introduce barrier divergence
}
