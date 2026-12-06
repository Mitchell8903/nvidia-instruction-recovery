// task: Compute N inverse kinematics solutions using Levenberg-Marquardt (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *positions, double *targets, double *jacobians, double *params, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Bounds-check and initialize shared memory
    __shared__ double shared_positions[256];
    __shared__ double shared_jacobians[256][3];
    __shared__ double shared_params[10];

    shared_positions[threadIdx.x] = positions[idx];
    for (int i = 0; i < 3; ++i) {
        shared_jacobians[threadIdx.x][i] = jacobians[idx * 3 + i];
    }
    for (int i = 0; i < 10; ++i) {
        shared_params[i] = params[i];
    }

    // Perform inverse kinematics computation
    double position_error = shared_positions[threadIdx.x] - targets[idx];
    double jacobian_norm = 0.0;
    for (int i = 0; i < 3; ++i) {
        jacobian_norm += shared_jacobians[threadIdx.x][i] * shared_jacobians[threadIdx.x][i];
    }
    jacobian_norm = sqrt(jacobian_norm);

    double lambda = 1.0;
    double step_size = position_error / (jacobian_norm + lambda);
    for (int i = 0; i < 3; ++i) {
        shared_positions[threadIdx.x] -= step_size * shared_jacobians[threadIdx.x][i];
    }

    // Write back the result
    positions[idx] = shared_positions[threadIdx.x];  // Remove __syncthreads() here
}
