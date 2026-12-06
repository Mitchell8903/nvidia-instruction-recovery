// task: Form Jacobian matrix for PnP reprojection error (float, using automatic differentiation on device).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_points: 3D points in space
//         out_points: 2D points in image
//         camera_params: intrinsic and extrinsic parameters
//         jacobian_out: Jacobian matrix to be filled
// bounds: None (all indices must be checked)
// launch: Grid-stride loop, each thread computes a row of the Jacobian
extern "C" __global__ void kernel_entry(const float* in_points, const float* out_points, 
                                         const float* camera_params, float* jacobian_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * gridDim.x * blockDim.x / 2) return;

    // Extract parameters
    float fx = camera_params[0];
    float fy = camera_params[1];
    float cx = camera_params[2];
    float cy = camera_params[3];
    float R11 = camera_params[4], R12 = camera_params[5], R13 = camera_params[6];
    float R21 = camera_params[7], R22 = camera_params[8], R23 = camera_params[9];
    float R31 = camera_params[10], R32 = camera_params[11], R33 = camera_params[12];
    float t1 = camera_params[13], t2 = camera_params[14], t3 = camera_params[15];

    // Extract point
    int point_idx = idx / 3;
    float x = in_points[point_idx * 3];
    float y = in_points[point_idx * 3 + 1];
    float z = in_points[point_idx * 3 + 2];

    // Compute projection
    float X = R11 * x + R12 * y + R13 * z + t1;
    float Y = R21 * x + R22 * y + R23 * z + t2;
    float Z = R31 * x + R32 * y + R33 * z + t3;

    // Avoid division by zero
    if (Z == 0.0f) return;

    // Compute reprojection error
    float u = fx * X / Z + cx;
    float v = fy * Y / Z + cy;

    // Extract measurement
    int meas_idx = point_idx * 2;
    float m_u = out_points[meas_idx];
    float m_v = out_points[meas_idx + 1];

    // Compute Jacobian elements
    float J_u1 = fx / Z - X * (fx * X * X + fy * Y * Y + Z * Z) / (Z * Z * Z);
    float J_u2 = 0.0f;
    float J_u3 = fx * X / (Z * Z);
    float J_v1 = 0.0f;
    float J_v2 = fy / Z - Y * (fx * X * X + fy * Y * Y + Z * Z) / (Z * Z * Z);
    float J_v3 = fy * Y / (Z * Z);

    // Write Jacobian row
    jacobian_out[idx] = J_u1;
    jacobian_out[0] = J_u2; // WAW data race here
    jacobian_out[idx + 6 * gridDim.x * blockDim.x / 2] = J_u3;
    jacobian_out[idx + 9 * gridDim.x * blockDim.x / 2] = J_v1;
    jacobian_out[idx + 12 * gridDim.x * blockDim.x / 2] = J_v2;
    jacobian_out[idx + 15 * gridDim.x * blockDim.x / 2] = J_v3;
}
