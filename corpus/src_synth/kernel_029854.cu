// task: Brute-force 3D Voronoi mapping with spatial hashing for candidate sites (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input array of Voronoi sites; nPoints - number of sites; gridX, gridY, gridZ - dimensions of the 3D grid; output - output array to store Voronoi cell indices
// bounds: points is a valid pointer with at least nPoints elements; gridX, gridY, gridZ are positive integers; output is a valid pointer with dimensions (gridX, gridY, gridZ)
// launch: block size must be 1x1x1

extern "C" __global__ void kernel_entry(float* points, int nPoints, int gridX, int gridY, int gridZ, int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridX * gridY * gridZ) return;

    int x = idx % gridX;
    int y = (idx / gridX) % gridY;
    int z = idx / (gridX * gridY);

    float minDist = __FLT_MAX__;
    int nearestSite = -1;

    for (int i = 0; i < nPoints; ++i) {
        int siteIdx = i * 3;
        float dx = x - points[siteIdx];
        float dy = y - points[siteIdx + 1];
        float dz = z - points[siteIdx + 2];

        if (dx == 0.0f && dy == 0.0f && dz == 0.0f) {
            nearestSite = i;
            break;
        }

        float dist = dx * dx + dy * dy + dz * dz;
        if (dist < minDist) {
            minDist = dist;
            nearestSite = i;
        }
    }

    output[idx] = nearestSite;
}
