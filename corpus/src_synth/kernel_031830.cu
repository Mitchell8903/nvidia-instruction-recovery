// task: Determine lane change desirability using MOBIL model (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   l_speed:    [Speed of the current vehicle]
//        r_speed:    [Speed of the right-adjacent vehicle]
//        l_gap:      [Gap to the left]
//        r_gap:      [Gap to the right]
// bounds: l_speed, r_speed, l_gap, r_gap are non-negative floats
// launch: Any grid/block size

__device__ float calculate_desirability(float l_speed, float r_speed, float l_gap, float r_gap) {
    if (l_speed > 0 && r_speed > 0 && l_gap > 0 && r_gap > 0) {
        float ds = 1.5f * l_speed; // Desired speed
        return (r_speed - l_speed) / ds + (l_gap - r_gap);
    } else {
        return -1.0f; // Invalid input
    }
}

extern "C" __global__ void kernel_entry(float* desirability, float* l_speeds, float* r_speeds, float* l_gaps, float* r_gaps, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds read introduced here
        desirability[idx] = calculate_desirability(l_speeds[idx], r_speeds[idx], l_gaps[idx], r_gaps[idx]);
    }
}
