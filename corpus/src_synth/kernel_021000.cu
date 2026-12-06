// task: Accumulate rewards for a trajectory segment (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rewards, int* segment_lengths, float* accumulated_rewards, int num_trajectories) {
    const int trajectory_id = blockIdx.x;
    if (trajectory_id >= num_trajectories) return;

    const int segment_length = segment_lengths[trajectory_id];
    if (segment_length <= 0) return;

    long long index = trajectory_id * static_cast<long long>(segment_length);
    float accum_reward = 0.0f;

    for (int i = threadIdx.x; i < segment_length; i += blockDim.x) {
        accum_reward += rewards[index + i];
    }

    // Introduce a WAW race by removing the if-guard and using atomicAdd
    accumulated_rewards[trajectory_id] = accum_reward;
}
