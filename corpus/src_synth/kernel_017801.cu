// task: Perform trajectory resampling to enforce time duration (linear interpolation, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   traj_in: input trajectory data as float pointers
// bounds: traj_in is at least (num_points - 1) * 3 elements
// launch: grid size = num_points / blockDim.x, block size = blockDim.x

extern "C" __global__ void kernel_entry(float* traj_out, const float* traj_in, int num_points, float target_duration)
{
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points) return;

    int prev_idx = static_cast<int>(tid * target_duration / (num_points - 1));
    int next_idx = prev_idx + 1;

    if (next_idx >= num_points) next_idx = num_points - 1;

    float t = (target_duration * tid - prev_idx * target_duration) / (next_idx - prev_idx);
    
    // Removed __syncthreads()

    traj_out[tid * 3] = traj_in[prev_idx * 3] + t * (traj_in[next_idx * 3] - traj_in[prev_idx * 3]);
    traj_out[tid * 3 + 1] = traj_in[prev_idx * 3 + 1] + t * (traj_in[next_idx * 3 + 1] - traj_in[prev_idx * 3 + 1]);
    traj_out[tid * 3 + 2] = traj_in[prev_idx * 3 + 2] + t * (traj_in[next_idx * 3 + 2] - traj_in[prev_idx * 3 + 2]);

    __syncthreads(); // Added back
}
