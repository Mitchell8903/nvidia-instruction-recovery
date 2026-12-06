// task: Compute 2D convex hull of a point set using float coordinates
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input array of points (x, y)
// bounds: gridDim.x * blockDim.x >= number of points
// launch: 1D grid with number of blocks equal to or greater than the number of points

__device__ int orientation(float x1, float y1, float x2, float y2, float x3, float y3) {
    return (y2 - y1) * (x3 - x2) - (y3 - y2) * (x2 - x1);
}

extern "C" __global__ void kernel_entry(float* points, int* hull, int nPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    __shared__ float shx[3], shy[3];
    __syncthreads();

    int sh_idx = 0;
    for (int i = idx; i < idx + 3 && i < nPoints; i++) {
        shx[sh_idx] = points[i * 2];
        shy[sh_idx++] = points[i * 2 + 1];
    }
    __syncthreads();

    int hullIdx = 0;
    if (idx == 0) {
        hull[hullIdx++] = idx;
    }

    for (int i = idx + 3; i < nPoints; i++) { // shifted index
        while (hullIdx > 1 && orientation(shx[hull[hullIdx - 2]], shy[hull[hullIdx - 2]], shx[hull[hullIdx - 1]], shy[hull[hullIdx - 1]], points[i * 2], points[i * 2 + 1]) <= 0) {
            hullIdx--;
        }
        hull[hullIdx++] = idx; // shifted index
    }

    __syncthreads();
}
