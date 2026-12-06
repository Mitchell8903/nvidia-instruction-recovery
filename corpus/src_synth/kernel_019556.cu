// task: Compute reprojection error for PnP (float, given camera pose and 3D points).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cam_mat[9] - Camera intrinsic matrix (3x3)
//         dist_coeffs[5] - Distortion coefficients (k1, k2, p1, p2, k3)
//         pose[16] - 4x4 camera pose matrix
//         points_3d[N * 3] - Input 3D points (N points, each point has 3 coordinates)
//         points_2d[N * 2] - Output 2D reprojection points (N points, each point has 2 coordinates)
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(const float* cam_mat, const float* dist_coeffs, const float* pose,
                                          const float* points_3d, float* points_2d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Unpack camera intrinsic matrix
    float fx = cam_mat[0];
    float fy = cam_mat[4];
    float cx = cam_mat[8];
    float cy = cam_mat[5];

    // Unpack distortion coefficients
    float k1 = dist_coeffs[0];
    float k2 = dist_coeffs[1];
    float p1 = dist_coeffs[2];
    float p2 = dist_coeffs[3];
    float k3 = dist_coeffs[4];

    // Unpack camera pose matrix
    float r11 = pose[0];  float r12 = pose[1];  float r13 = pose[2];  float t1 = pose[3];
    float r21 = pose[4];  float r22 = pose[5];  float r23 = pose[6];  float t2 = pose[7];
    float r31 = pose[8];  float r32 = pose[9];  float r33 = pose[10]; float t3 = pose[11];

    // Extract 3D point
    float x = points_3d[idx * 3 + 0];
    float y = points_3d[idx * 3 + 1];
    float z = points_3d[idx * 3 + 2];

    // Transform to camera coordinates
    float Xc = r11 * x + r12 * y + r13 * z + t1;
    float Yc = r21 * x + r22 * y + r23 * z + t2;
    float Zc = r31 * x + r32 * y + r33 * z + t3;

    // Normalize
    float Xn = Xc / Zc;
    float Yn = Yc / Zc;

    // Apply distortion
    float r2 = Xn * Xn + Yn * Yn;
    float x_distorted = Xn * (1.0f + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2) +
                        2.0f * p1 * Xn * Yn + p2 * (r2 + 2.0f * Xn * Xn);
    float y_distorted = Yn * (1.0f + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2) +
                        2.0f * p2 * Xn * Yn + p1 * (r2 + 2.0f * Yn * Yn);

    // Project to image plane
    float u = fx * x_distorted + cx;
    float v = fy * y_distorted + cy;

    // Store result (oob read here)
    points_2d[idx * 2 + 1] = v; // Change this line to points_2d[idx * 2 + 0] = u;
}
