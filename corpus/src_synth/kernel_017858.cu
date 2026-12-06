// task: Compute path curvature from cubic Bezier control points (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float cubicBezier(float t, float p0, float p1, float p2, float p3) {
    float u = 1 - t;
    float tt = t * t;
    float uu = u * u;
    float uuu = uu * u;
    float ttt = tt * t;

    return (u * uuu * p0 + 3 * u * uu * t * p1 + 3 * u * tt * t * p2 + ttt * p3);
}

__device__ float computeCurvature(float t, float p0, float p1, float p2, float p3) {
    float dt = 0.0001f;
    float dp1 = cubicBezier(t + dt, p0, p1, p2, p3) - cubicBezier(t, p0, p1, p2, p3);
    float dp2 = cubicBezier(t, p0, p1, p2, p3) - cubicBezier(t - dt, p0, p1, p2, p3);
    return (dp1 * dp2 < 0 ? 0 : abs(dp1 * dp2 / pow(dt, 2)));
}

extern "C" __global__ void kernel_entry(float* inputPoints, float* outputCurvatures) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Introduce out-of-bounds read by shifting the index by +1
    float p0 = inputPoints[idx * 4 + 1]; // Original: inputPoints[idx * 4]
    float p1 = inputPoints[idx * 4 + 2];
    float p2 = inputPoints[idx * 4 + 3];
    float p3 = inputPoints[idx * 4 + 4]; // Original: inputPoints[idx * 4 + 3]

    float t = idx / (gridDim.x * blockDim.x - 1.0f);
    float curvature = computeCurvature(t, p0, p1, p2, p3);

    outputCurvatures[idx] = curvature;
}
