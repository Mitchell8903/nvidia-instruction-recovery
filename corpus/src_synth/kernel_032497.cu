// task: Solvent accessible surface area (SASA) calculation (float, probe sphere method)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: float* - input points array, numPoints: int - number of points, radius: float - probe radius, sasa: float* - output SASA array
// bounds: numPoints > 0, radius >= 0
// launch: block size = 256, grid size calculated based on numPoints

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

__device__ int isPointInside(float x, float y, float z, float px, float py, float pz, float radius) {
    return distance(x, y, z, px, py, pz) < radius;
}

extern "C" __global__ void kernel_entry(const float* points, int numPoints, float radius, float* sasa) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float pointX = points[idx * 3];
    float pointY = points[idx * 3 + 1];
    float pointZ = points[idx * 3 + 2];

    sasa[idx] = 0.0f;
    for (int i = 0; i < numPoints; ++i) {
        if (i == idx) continue;

        float otherX = points[i * 3];
        float otherY = points[i * 3 + 1];
        float otherZ = points[i * 3 + 2];

        if (isPointInside(pointX, pointY, pointZ, otherX, otherY, otherZ, radius)) {
            sasa[idx] += radius;
        }
    }
}
