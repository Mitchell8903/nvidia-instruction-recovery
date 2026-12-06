// task: JFA to output a binary image of Voronoi cell boundaries (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   imgWidth(int), imgHeight(int), points(float*), numPoints(int)
// bounds: 0 <= x < imgWidth, 0 <= y < imgHeight, 0 < numPoints
// launch: gridDim.x * blockDim.x >= imgWidth, gridDim.y * blockDim.y >= imgHeight

extern "C" __global__ void kernel_entry(int imgWidth, int imgHeight, float* points, int numPoints, float* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgWidth || y >= imgHeight) return;

    float closestDist = __FLT_MAX__;
    for (int i = 0; i < numPoints; ++i) {
        long long idx = i * 2;
        float dx = x - points[idx];
        float dy = y - points[idx + 1];
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist < closestDist) {
            closestDist = dist;
        }
    }

    output[y * imgWidth + x] = closestDist; // WAW data race here
}
