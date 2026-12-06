// task: Compute reprojection error for PnP (half, given camera pose and 3D points).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   projMatrices: [in] array of projection matrices (4x4)
//         points3D:     [in] array of 3D points (4xN) in homogeneous coordinates
//         points2D:     [out] array of reprojection errors (1xN)
//         N:            [in] number of points
// bounds: projMatrices is aligned to 256 bytes, points3D and points2D are aligned to 128 bytes
// launch: gridDim.x * blockDim.x >= N, blockDim.y == 1

__device__ float projectPoint(const float4& point, const float* projMatrix) {
    float4 projected = make_float4(
        projMatrix[0] * point.x + projMatrix[4] * point.y + projMatrix[8] * point.z + projMatrix[12],
        projMatrix[1] * point.x + projMatrix[5] * point.y + projMatrix[9] * point.z + projMatrix[13],
        projMatrix[2] * point.x + projMatrix[6] * point.y + projMatrix[10] * point.z + projMatrix[14],
        projMatrix[3] * point.x + projMatrix[7] * point.y + projMatrix[11] * point.z + projMatrix[15]
    );
    return sqrtf(projected.x * projected.x / projected.w + projected.y * projected.y / projected.w);
}

extern "C" __global__ void kernel_entry(const float* projMatrices, const float* points3D, float* points2D, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float4 point3D = make_float4(points3D[idx * 4], points3D[idx * 4 + 1], points3D[idx * 4 + 2], points3D[idx * 4 + 3]);
    const float* projMatrix = &projMatrices[blockIdx.y * 16];
    
    float error = projectPoint(point3D, projMatrix);
    points2D[idx] = error;
}
