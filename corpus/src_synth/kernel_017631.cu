// task: Compute N robot manipulator end-effector accelerations from joint accelerations (float)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(int n, float* joint_accs, float* end_effector_accs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Example computation: add all joint accelerations as a simple model
        float acc = 0.0f;
        for (int j = 0; j < 6; ++j) { // Assuming 6 degrees of freedom
            acc += joint_accs[idx * 6 + j];
        }
        __syncthreads(); // Added synchronization barrier
        end_effector_accs[idx] = acc;
    }
}
