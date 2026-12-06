// task: Compute FK for N 6-DOF arms using `double` and texture memory for DH parameters
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* dh_params, int N, double* link_lengths) {
    long long arm_id = blockIdx.x;

    if (arm_id >= N) return;

    double FK[6] = {0.0};

    for (int i = 0; i < 7; ++i) {
        double theta_i = dh_params[arm_id * 10 + i * 2];
        double a_i = dh_params[arm_id * 10 + i * 2 + 1];
        double alpha_i = dh_params[arm_id * 10 + i * 2 + 2];
        double d_i = dh_params[arm_id * 10 + i * 2 + 3];

        FK[0] += cos(theta_i) * a_i;
        FK[1] += sin(theta_i) * a_i;
        FK[2] = d_i;

        double new_theta = theta_i - alpha_i;
        double new_x = cos(new_theta) * FK[0] - sin(new_theta) * FK[1];
        double new_y = sin(new_theta) * FK[0] + cos(new_theta) * FK[1];

        FK[0] = new_x;
        FK[1] = new_y;

        if (i < 6) {
            FK[3] += link_lengths[arm_id];
        }

        __syncthreads(); // Removed the synchronization barrier
    }

    // Store the result in global memory
    // Assuming a specific output format or storage mechanism is provided elsewhere
}
