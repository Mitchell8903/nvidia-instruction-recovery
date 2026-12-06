// task: Compute the probability of a lane change based on gap acceptance (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gap_acceptance: float - The maximum gap distance a vehicle is willing to accept for a lane change
// bounds: gap_acceptance >= 0
// launch: N threads, 1 block

__device__ bool can_change_lane(float current_gap, float gap_acceptance) {
    return current_gap <= gap_acceptance;
}

extern "C" __global__ void kernel_entry(float* gaps, float gap_acceptance, int n_lanes, char* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_lanes) {
        return;
    }

    bool can_change = can_change_lane(gaps[idx], gap_acceptance);
    results[idx] = can_change ? 1 : 0;

    // Out-of-bounds read injection
    float out_of_bounds_value = gaps[idx + 1];
}
