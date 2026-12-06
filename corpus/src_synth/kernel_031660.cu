// task: Generator ramp rate limit enforcement (P_new <= P_old + ramp_rate, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   P_new (input), P_old (input), ramp_rate (input)
// bounds: P_new, P_old, ramp_rate are valid floats
// launch: Grid-stride loop with explicit bounds checks

__device__ float enforce_ramp_rate(float P_new, float P_old, float ramp_rate) {
    if (P_new > P_old + ramp_rate) {
        return P_old + ramp_rate;
    }
    return P_new;
}

extern "C" __global__ void kernel_entry(const float* P_new, const float* P_old, const float* ramp_rate, float* P_out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 1) return; // Change <= to <

    P_out[idx] = enforce_ramp_rate(P_new[idx], P_old[idx], ramp_rate[idx]); // Shift read index by +1
}
