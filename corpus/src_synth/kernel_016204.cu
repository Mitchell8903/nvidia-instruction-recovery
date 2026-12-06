// task: Update agent energy based on metabolic rate (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   energy_ptr: pointer to the energy of an agent
// bounds: 0 <= *energy_ptr < 2^63, valid energy value
// launch: grid-stride loop with block size of 1

__device__ double clamp(double value, double min_val, double max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(double *energy_ptr) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx == 0) {
        double metabolic_rate = 0.1; // Example metabolic rate
        double new_energy = clamp(*energy_ptr - metabolic_rate, 0.0, 100.0);
        *energy_ptr = new_energy;
    }
}
