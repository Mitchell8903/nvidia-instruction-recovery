// task: Find initial containing triangle using a 2D k-d tree lookup (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input array of float coordinates [x1, y1, x2, y2, ..., xn, yn]
// bounds: points must be in normalized device coordinates (0-1)
// launch: grid stride loop; block size (32, 32) recommended

__device__ int findTriangle(const float* points, int numPoints, float x, float y) {
    int triangleIndex = -1;
    for (int i = 0; i < numPoints; i += 3) {
        float x1 = points[i];
        float y1 = points[i + 1];
        float x2 = points[i + 2];
        float y2 = points[i + 3];

        if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
            triangleIndex = i / 3;
            break;
        }
    }
    return triangleIndex;
}

extern "C" __global__ void kernel_entry(const float* points, int numPoints, const float* queryX, const float* queryY, int* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints / 3) {
        float x = queryX[idx];
        float y = queryY[idx];
        int triangleIndex = findTriangle(points, numPoints, x, y);
        // Remove __syncthreads() to introduce WAR race
        results[idx] = triangleIndex;
    }
}
