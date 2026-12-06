// task: Calculate the area of each 2D Delaunay triangle (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - array of 2D points
// bounds: points is a valid array of size at least 3 * numPoints, points[0] to points[numPoints*2-1] are valid
// launch: grid-stride loop over all triangles

extern "C" __global__ void kernel_entry(float* areas, const float* points, int numPoints) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < numPoints - 2) {
        const int i = 3 * tid;
        const int j = 3 * ((tid + 1) % (numPoints - 2));
        const int k = 3 * ((tid + 2) % (numPoints - 2));

        float x1 = points[i];
        float y1 = points[i + 1];
        float x2 = points[j];
        float y2 = points[j + 1];
        float x3 = points[k];
        float y3 = points[k + 1];

        areas[tid] = 0.5f * fabs(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2));
    }
}
