// task: Interpolate N joint trajectories using parabolic blends (float)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(int joint_count, int trajectory_count, int points_per_trajectory, int time_steps, float* input_trajectories, float* output_interpolated) {
    const int joint_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (joint_idx >= joint_count) return;

    for (int traj_idx = 0; traj_idx < trajectory_count; ++traj_idx) {
        for (int time_step = 1; time_step < points_per_trajectory - 1; ++time_step) {
            const int base_index = joint_idx * trajectory_count * points_per_trajectory + traj_idx * points_per_trajectory;
            const float t0 = input_trajectories[base_index + time_step - 1];
            const float t1 = input_trajectories[base_index + time_step]; // Read t1 before computing a and b
            const float t2 = input_trajectories[base_index + time_step + 1];

            const float a = (t2 - 2 * t1 + t0) / 2.0f;
            const float b = (-3 * t2 + 4 * t1 - t0) / 2.0f;

            for (int step = 0; step < time_steps; ++step) {
                const float s = static_cast<float>(step) / time_steps;
                output_interpolated[base_index + time_step] = a * s * s + b * s + t1;
            }
        }
    }
}
