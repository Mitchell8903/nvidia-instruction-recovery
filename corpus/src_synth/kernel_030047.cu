// task: Identify all edges that violate the Delaunay criterion using double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input array of 2D points (float)
//         numPoints - number of points in the input array
//         edges - output array to store indices of violating edges (int)
// bounds: numPoints >= 3, points are valid 2D float coordinates
// launch: grid size and block size based on numPoints
extern "C" __global__ void kernel_entry(const float* points, int numPoints, int* edges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints - 1) return;

    const float* p0 = &points[idx * 2];
    const float* p1 = &points[(idx + 1) * 2];

    for (int j = idx + 2; j < numPoints; ++j) {
        const float* p2 = &points[j * 2];

        // Calculate vectors
        float dx01 = p1[0] - p0[0], dy01 = p1[1] - p0[1];
        float dx02 = p2[0] - p0[0], dy02 = p2[1] - p0[1];

        // Calculate cross product to determine orientation
        double crossProduct = (double)dx01 * dy02 - (double)dy01 * dx02;

        if (crossProduct <= 0.0) {
            edges[idx * 2] = j;
            edges[idx * 2 + 1] = idx + 1;
            return;
        }
    }

    edges[idx * 2] = -1;
    edges[idx * 2 + 1] = -1;

    __syncthreads();
}
