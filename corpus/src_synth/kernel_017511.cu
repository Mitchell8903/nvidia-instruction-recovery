// task: Calculate geometric Jacobian for N 7-DOF arms using `double` precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* jacobian,
    const double* joint_angles,
    const double* link_lengths,
    int N
) {
    long long arm_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (arm_idx >= N) return;

    for (int i = 0; i < 6; ++i) {
        jacobian[arm_idx * 42 + i] = -sin(joint_angles[arm_idx * 7 + i]); // WAW race here
        for (int j = 0; j <= i; ++j) {
            double angle_sum = 0.0;
            for (int k = 0; k <= j; ++k) {
                int offset = (i - k) * (k + 1) / 2 + k;
                if (offset >= 6) break;
                angle_sum += link_lengths[arm_idx * 7 + offset] * cos(joint_angles[arm_idx * 7 + k]);
            }
            jacobian[arm_idx * 42 + i] += -sin(joint_angles[arm_idx * 7 + i - j]) * angle_sum;
        }
    }

    __syncthreads();
}
