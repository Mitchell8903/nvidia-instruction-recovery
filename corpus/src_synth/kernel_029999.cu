// task: Identify non-Delaunay edges connected to a new point for double data
// injection_type: safe

#include <cuda_runtime.h>

// args:   points (input), numPoints (input), newPoint (input), result (output)
// bounds: numPoints > 0, points and newPoint are valid arrays of size at least numPoints * 2
// launch: numBlocks * blockDim.x >= numPoints

extern "C" __global__ void kernel_entry(double* points, int numPoints, double* newPoint, bool* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        double dx1 = points[idx * 2] - newPoint[0];
        double dy1 = points[idx * 2 + 1] - newPoint[1];
        double dist1 = sqrt(dx1 * dx1 + dy1 * dy1);

        double dx2 = points[(idx + 1) % numPoints * 2] - newPoint[0];
        double dy2 = points[(idx + 1) % numPoints * 2 + 1] - newPoint[1];
        double dist2 = sqrt(dx2 * dx2 + dy2 * dy2);

        if (dist1 > dist2) {
            result[idx] = true;
        } else {
            result[idx] = false;
        }
    }
}
