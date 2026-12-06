// task: Reprojection error computation (float 3D points, 2D pixels, intrinsics)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pts_d    - input device array of 3D points (N x 3)
//         pts_p    - output device array for reprojection errors (N x 1)
//         K        - input device matrix of intrinsic parameters (3 x 3)
//         N        - number of points
// bounds: N > 0, K is a valid 3x3 matrix
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float* pts_d, float* pts_p, const float* K, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load 3D point
    float x = pts_d[idx * 3];
    float y = pts_d[idx * 3 + 1];
    float z = pts_d[idx * 3 + 2];

    // Intrinsic matrix K
    const float fx = K[0];
    const float fy = K[4];
    const float cx = K[8];
    const float cy = K[5];

    // Reproject point
    float u = fx * x / z + cx;
    float v = fy * y / z + cy;

    // Compute reprojection error
    float reproj_error = sqrtf((u - idx) * (u - idx) + (v - idx) * (v - idx));

    // Store result
    pts_p[idx] = reproj_error;
}
