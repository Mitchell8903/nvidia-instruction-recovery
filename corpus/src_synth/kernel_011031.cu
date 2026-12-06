// task: Calculate potential future exposure (PFE) profile over time (float, multiple time points)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   PFE_profile[out] - output array of PFE values
//         current_exposure[in] - current exposure value
//         growth_rate[in] - growth rate per time point (float)
//         decay_factor[in] - decay factor per time point (float)
//         num_points[in] - number of future time points (int)
// bounds: num_points > 0, growth_rate and decay_factor are valid floats
// launch: gridDim.x * blockDim.x >= num_points

extern "C" __global__ void kernel_entry(float* PFE_profile, float current_exposure, float growth_rate, float decay_factor, int num_points) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx < num_points) {
        float pfe_value = current_exposure;
        for (int i = 0; i < global_idx; ++i) {
            pfe_value *= growth_rate;
            pfe_value /= decay_factor;
        }
        PFE_profile[global_idx] = pfe_value; // Remove __syncthreads() here
    }
}
