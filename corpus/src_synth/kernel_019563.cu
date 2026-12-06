// task: Compute residual vector for PnP reprojection error (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p3d: 3D points in world space (float), n: number of points, q2d: 2D image points (float), fx: focal length x (float), fy: focal length y (float), cx: optical center x (float), cy: optical center y (float)
// bounds: p3d has enough elements, q2d has enough elements, n is positive
// launch: grid-stride loop over points, block size must accommodate point access

__device__ float projectPoint(const float* p3d, float fx, float fy, float cx, float cy) {
    float px = p3d[0];
    float py = p3d[1];
    float pz = p3d[2];
    float invPz = 1.0f / pz;
    return fx * px * invPz + cx;
}

__device__ float projectPointY(const float* p3d, float fy, float cy) {
    float py = p3d[1];
    float pz = p3d[2];
    float invPz = 1.0f / pz;
    return fy * py * invPz + cy;
}

extern "C" __global__ void kernel_entry(float* residual, const float* p3d, const float* q2d, int n, float fx, float fy, float cx, float cy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float px = projectPoint(p3d + idx * 3, fx, fy, cx, cy);
    float py = projectPointY(p3d + idx * 3, fy, cy);

    residual[idx] = sqrtf((px - q2d[idx * 2]) * (px - q2d[idx * 2]) + (py - q2d[idx * 2 + 1]) * (py - q2d[idx * 2 + 1]));
}
