// task: Process point insertion for a double point by finding hole and marking triangles
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* points, double* hole, int* triangleIndices, int numPoints, int* triangleHoles, int numTriangles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) return;

    double px = points[idx * 2];
    double py = points[idx * 2 + 1];

    bool inHole = false;
    for (int i = 0; i < numTriangles; ++i) {
        long long triIdx = triangleIndices[i] * 3;
        double x1 = points[triIdx * 2];
        double y1 = points[triIdx * 2 + 1];
        double x2 = points[triIdx * 2 + 2];
        double y2 = points[triIdx * 2 + 3];
        double x3 = points[triIdx * 2 + 4];
        double y3 = points[triIdx * 2 + 5];

        bool b1 = (py > y1) != (py > y2);
        bool c1 = px < (x2 - x1) * (py - y1) / (y2 - y1) + x1;
        if (b1 && c1) {
            inHole = !inHole;  // Remove __syncthreads() here
        }
    }

    triangleHoles[idx] = inHole ? 1 : 0;
}
