// task: Apply rigid body transformation (translation, rotation) to a point cloud (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: input point cloud (float3), nPoints: number of points, translation: float3, rotation: 4x4 matrix (float)
// bounds: nPoints > 0, translation and rotation are valid inputs
// launch: gridDim.x * blockDim.x >= nPoints

__device__ __forceinline__ float3 transformPoint(const float3& point, const float* translation, const float* rotation) {
    float3 transformed;
    transformed.x = rotation[0] * point.x + rotation[4] * point.y + rotation[8] * point.z + translation[0];
    transformed.y = rotation[1] * point.x + rotation[5] * point.y + rotation[9] * point.z + translation[1];
    transformed.z = rotation[2] * point.x + rotation[6] * point.y + rotation[10] * point.z + translation[2];
    return transformed;
}

extern "C" __global__ void kernel_entry(float* points, int nPoints, float* translation, const float* rotation) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(nPoints)) return;

    float3 point = {points[tid * 3], points[tid * 3 + 1], points[tid * 3 + 2]};
    float3 transformed = transformPoint(point, translation, rotation);

    points[tid * 3] = transformed.x;
    points[tid * 3 + 1] = transformed.y;
    points[tid * 3 + 2] = transformed.z; // OUT-OF-BOUNDS WRITE: should be points[tid * 3 + 2]
}
