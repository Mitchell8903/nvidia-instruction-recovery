// task: Calculate 6-DOF robot manipulator workspace points (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q1, q2, q3, q4, q5, q6 - joint angles in radians
// bounds: 0 <= q1, q2, q3, q4, q5, q6 < 2*pi
// launch: gridDim.x * blockDim.x >= 6 (number of DOF)

extern "C" __global__ void kernel_entry(float* out, const float* q1, const float* q2, const float* q3, const float* q4, const float* q5, const float* q6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 6) return;

    __shared__ float s_q[6];
    s_q[idx] = q1[idx]; // Removed the conditional checks
    __syncthreads();

    float x = s_q[0] * cos(s_q[1]) * cos(s_q[2]);
    float y = s_q[0] * sin(s_q[1]) * cos(s_q[2]);
    float z = s_q[0] * sin(s_q[2]);

    out[idx] = x;
}
