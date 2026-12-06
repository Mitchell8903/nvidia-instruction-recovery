// task: Compute the volume of each 3D Delaunay tetrahedron (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - array of floats representing 3D coordinates, n - number of points
// bounds: points is a multiple of 4 and contains at least 4 points
// launch: gridDim.x * blockDim.x * blockDim.y must be >= n / 4

__device__ float det(float a11, float a12, float a13,
                     float a21, float a22, float a23,
                     float a31, float a32, float a33) {
    return a11 * (a22 * a33 - a23 * a32) -
           a12 * (a21 * a33 - a23 * a31) +
           a13 * (a21 * a32 - a22 * a31);
}

extern "C" __global__ void kernel_entry(float* points, float* volumes, int n) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n / 4) return;

    // Extract four points for the tetrahedron
    int idx = tid * 4;
    float p1x = points[idx * 3];
    float p1y = points[idx * 3 + 1];
    float p1z = points[idx * 3 + 2];

    float p2x = points[(idx + 1) * 3];
    float p2y = points[(idx + 1) * 3 + 1];
    float p2z = points[(idx + 1) * 3 + 2];

    float p3x = points[(idx + 2) * 3];
    float p3y = points[(idx + 2) * 3 + 1];
    float p3z = points[(idx + 2) * 3 + 2];

    float p4x = points[(idx + 3) * 3];
    float p4y = points[(idx + 3) * 3 + 1];
    float p4z = points[(idx + 3) * 3 + 2];

    // Calculate the volume using the determinant of a matrix
    volumes[tid] = abs(det(p2x - p1x, p3x - p1x, p4x - p1x,
                          p2y - p1y, p3y - p1y, p4y - p1y,
                          p2z - p1z, p3z - p1z, p4z - p1z)) / 6.0f;

    // Introduce barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }
}
