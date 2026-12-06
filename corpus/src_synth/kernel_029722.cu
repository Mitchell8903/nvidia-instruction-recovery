// task: Determine if a grid cell is inside a Voronoi region of a specific site (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float x0, y0, z0 - coordinates of the site
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: grid-stride loop over all (x, y, z) in the grid

__device__ __forceinline__ float squaredDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

extern "C" __global__ void kernel_entry(float x0, float y0, float z0, float* output, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    float minDist = squaredDistance(idx, idy, idz, x0, y0, z0);
    bool inside = true;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                float dist = squaredDistance(idx + dx, idy + dy, idz + dz, x0, y0, z0);
                if (dist < minDist) {
                    inside = false;
                    break;
                }
            }
            if (!inside) break;
        }
        if (!inside) break;
    }

    output[idx * width * height + idy * width + idz] = inside ? 1.0f : 0.0f;
}
