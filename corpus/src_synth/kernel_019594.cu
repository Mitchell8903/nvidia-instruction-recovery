// task: Compute Jacobian of reprojection error w.r.t. 3D point (float, one point).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* points,
    float* intrinsics,
    float* depths,
    float* reprojections,
    float* jacobians,
    int n_points)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    __shared__ float shared_point[3];
    __shared__ float shared_intrinsics[9];

    // Load point and intrinsics into shared memory
    shared_point[0] = points[idx * 3 + 0];
    shared_point[1] = points[idx * 3 + 1];
    shared_point[2] = points[idx * 3 + 2];
    shared_intrinsics[0] = intrinsics[0];
    shared_intrinsics[1] = intrinsics[1];
    shared_intrinsics[2] = intrinsics[2];
    shared_intrinsics[3] = intrinsics[3];
    shared_intrinsics[4] = intrinsics[4];
    shared_intrinsics[5] = intrinsics[5];
    shared_intrinsics[6] = intrinsics[6];
    shared_intrinsics[7] = intrinsics[7];
    shared_intrinsics[8] = intrinsics[8];

    if (threadIdx.x < blockDim.x) {
        __syncthreads();
    }

    // Compute reprojection error and Jacobian
    const float depth = depths[idx];
    const float z_inv = 1.0f / depth;
    const float x_pred = shared_intrinsics[0] * shared_point[0] * z_inv + shared_intrinsics[2];
    const float y_pred = shared_intrinsics[4] * shared_point[1] * z_inv + shared_intrinsics[5];
    const float err_x = x_pred - reprojections[idx * 2 + 0];
    const float err_y = y_pred - reprojections[idx * 2 + 1];

    jacobians[idx * 9 + 0] = -shared_point[0] * z_inv;
    jacobians[idx * 9 + 1] = 0.0f;
    jacobians[idx * 9 + 2] = shared_intrinsics[0] * depth / (z_inv * z_inv);
    jacobians[idx * 9 + 3] = 0.0f;
    jacobians[idx * 9 + 4] = -shared_point[1] * z_inv;
    jacobians[idx * 9 + 5] = 0.0f;
    jacobians[idx * 9 + 6] = shared_intrinsics[4] * depth / (z_inv * z_inv);
    jacobians[idx * 9 + 7] = 0.0f;
    jacobians[idx * 9 + 8] = -1.0f;
}
