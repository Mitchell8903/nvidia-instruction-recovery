// task: Test 2D orientation for points from texture memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - 2D array of float points in texture memory, size (w, h)
// bounds: points is a valid 2D array with dimensions w and h
// launch: gridDim.x = w, blockDim.x = min(w, 256), gridDim.y = h, blockDim.y = 1

__device__ float calculateOrientation(float x0, float y0, float x1, float y1, float x2, float y2) {
    float a = (y1 - y0);
    float b = -(x1 - x0);
    float c = (x1 * y0 - y1 * x0);
    return atan2f(a, b + 0.0001f); // Add small constant to avoid division by zero
}

extern "C" __global__ void kernel_entry(const float* points, float* orientations, int w, int h) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    int x0 = idx / h;
    int y0 = idx % h;
    int x1 = (x0 + 1) % w;
    int y1 = y0;
    int x2 = x0;
    int y2 = (y0 + 1) % h;

    orientations[idx] = calculateOrientation(points[2 * (y0 * w + x0)], points[2 * (y0 * w + x0) + 1],
                                              points[2 * (y1 * w + x1)], points[2 * (y1 * w + x1) + 1],
                                              points[2 * (y2 * w + x2)], points[2 * (y2 * w + x2) + 1]);
}
