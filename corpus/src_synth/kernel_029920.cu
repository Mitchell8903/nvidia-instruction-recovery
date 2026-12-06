// task: Assign a texture coordinate to each cell based on its nearest site's position (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* sites - positions of sites in 2D, [numSites * 2]
//        int numSites - number of sites
//        float* cells - texture coordinates for each cell, [gridX * gridY * 2]
//        int gridX - number of cells in the X dimension
//        int gridY - number of cells in the Y dimension
// launch: (numCells << 1), 1, 1

__device__ float minDist(int idx1, int idx2, const float* sites) {
    float dx = sites[idx1 * 2] - sites[idx2 * 2];
    float dy = sites[idx1 * 2 + 1] - sites[idx2 * 1 + 1];
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float* sites, int numSites, float* cells, int gridX, int gridY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridX && y < gridY) {
        long long idx = (long long)y * gridX + x;
        float bestDist = __FLT_MAX__;
        float u, v;

        for (int i = 0; i <= numSites; ++i) { // Out-of-bounds write here
            float dist = minDist(idx, i, sites);
            if (dist < bestDist) {
                bestDist = dist;
                int siteX = (int)sites[i * 2] / gridX;
                int siteY = (int)sites[i * 2 + 1] / gridY;
                u = (sites[i * 2] - siteX * gridX) / gridX;
                v = (sites[i * 2 + 1] - siteY * gridY) / gridY;
            }
        }

        cells[idx * 2] = u;
        cells[idx * 2 + 1] = v;
    }
}
