// task: Compute N robot end-effector force-torque wrenches given joint torques and Jacobians (float)
// injection_type: war_data_race

// args:   N (number of robots), J (Jacobian matrix for a single robot, row-major), T (torque vector for a single robot), F (output force-torque wrench vector for each robot)
// bounds: N > 0, J is Nx6, T is Nx6, F is Nx6
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int N, const float* J, const float* T, float* F) {
    int robotIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (robotIdx < N) {
        for (int i = 0; i < 6; ++i) {
            float sum = 0.0f; // Introduce a local variable to avoid WAR
            for (int j = 0; j < 6; ++j) {
                sum += J[robotIdx * 36 + i * 6 + j] * T[robotIdx * 6 + j];
            }
            F[robotIdx * 6 + i] = sum; // Write to F after the loop
        }
    }
}
