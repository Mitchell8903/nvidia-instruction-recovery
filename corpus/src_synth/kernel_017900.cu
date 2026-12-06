// task: Compute path curvature from a sequence of 2D points (float, three-point method).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateCurvature(float x1, float y1, float x2, float y2, float x3, float y3) {
    float num = (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    float den = sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1)) * 
                sqrt((x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2));
    return num / den;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* curvature, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n - 2) {
        return;
    }

    curvature[idx] = calculateCurvature(x[idx], y[idx], x[idx+1], y[idx+1], x[idx+2], y[idx+2]);
}
