// task: Calculate Jacobian for planar 3-DOF manipulator (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q1: joint angle 1 in radians, float
//         q2: joint angle 2 in radians, float
//         q3: joint angle 3 in radians, float
// bounds: None
// launch: Any grid and block size; expects single thread
extern "C" __global__ void kernel_entry(float* out_jacobian, const float q1, const float q2, const float q3) {
    // Jacobian for a planar 3-DOF manipulator with Denavit-Hartenberg parameters
    // Assuming base frame at (0,0) and origin of first joint at (l1, 0)
    const float l1 = 1.0f; // length of link 1
    const float l2 = 1.0f; // length of link 2
    const float l3 = 1.0f; // length of link 3

    // Jacobian matrix
    out_jacobian[0] = -l1 * sin(q1) - (l2 * cos(q2)) * sin(q1 + q2) - (l3 * cos(q3 + q2)) * sin(q1 + q2);
    out_jacobian[1] = l1 * cos(q1) - (l2 * cos(q2)) * cos(q1 + q2) - (l3 * cos(q3 + q2)) * cos(q1 + q2);
    out_jacobian[2] = 0.0f;
    // Removed __syncthreads()
    out_jacobian[3] = -l2 * sin(q2) * sin(q1 + q2) - l3 * sin(q3 + q2) * sin(q1 + q2);
    out_jacobian[4] = l2 * cos(q2) * sin(q1 + q2) + l3 * cos(q3 + q2) * sin(q1 + q2);
    out_jacobian[5] = 0.0f;
}
