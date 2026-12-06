// task: Calculate Jacobian for a prismatic joint (float3 axis, float3 anchor_A,B)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* J_out, const float* axis_A, const float* axis_B, const float3* anchor_A, const float3* anchor_B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 12) return; // Jacobian for prismatic joint is a 3x4 matrix

    __shared__ float s_axis[3];
    __shared__ float3 s_anchor_A, s_anchor_B;

    if (threadIdx.x == 0) {
        s_axis[0] = axis_A[0]; s_axis[1] = axis_A[1]; s_axis[2] = axis_A[2];
        s_anchor_A.x = anchor_A[idx].x; s_anchor_A.y = anchor_A[idx].y; s_anchor_A.z = anchor_A[idx].z;
    }
    if (threadIdx.x == 1) {
        s_axis[0] = axis_B[0]; s_axis[1] = axis_B[1]; s_axis[2] = axis_B[2];
        s_anchor_B.x = anchor_B[idx].x; s_anchor_B.y = anchor_B[idx].y; s_anchor_B.z = anchor_B[idx].z;
    }
    // Removed __syncthreads()
    float J[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (idx == 0) {
        J[0] = -s_axis[0];
        J[1] = -s_axis[1];
        J[2] = -s_axis[2];
    } else if (idx < 3) {
        J[0] = s_axis[idx-1];
        J[1] = -s_axis[(idx+1)%3];
        J[2] = 0.0f;
    }
    __syncthreads();
    J_out[idx * 4 + blockIdx.x] = J[blockIdx.y];
}
