// task: Verify Delaunay property for all faces using `double` precision check
// injection_type: oob_read

#include <cuda_runtime.h>
#define DELTA 1e-9

__device__ double det(double a, double b, double c, double d) {
    return a * d - b * c;
}

extern "C" __global__ void kernel_entry(const double* points, const int* indices, int numPoints, int numIndices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numIndices / 3) {
        int i1 = indices[idx * 3];
        int i2 = indices[idx * 3 + 1];
        int i3 = indices[idx * 3 + 2];

        double x1 = points[i1 * 2]; // Out-of-bounds read
        double y1 = points[i1 * 2 + 1]; // Out-of-bounds read
        double x2 = points[i2 * 2];
        double y2 = points[i2 * 2 + 1];
        double x3 = points[i3 * 2];
        double y3 = points[i3 * 2 + 1];

        double d1 = det(x2 - x1, y2 - y1, x3 - x1, y3 - y1);
        double d2 = det(y2 - y1, x2 - x1, y3 - y1, x3 - x1);
        double d3 = det(x2 - x1, y2 - y1, x3 - x1, y3 - y1);

        if (fabs(d1) < DELTA || fabs(d2) < DELTA || fabs(d3) < DELTA) {
            // Not a Delaunay property
            __syncthreads();
            return;
        }
    }
}
