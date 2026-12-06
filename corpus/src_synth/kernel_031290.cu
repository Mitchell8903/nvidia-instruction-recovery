// task: Compute oil-gas solubility (Rs) using Standing's correlation (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: Pressure in psia (float), t: Temperature in °F (float)
// bounds: p >= 0, t > 0
// launch: threads_per_block = 256, min_blocks = 1

__device__ double standing_correlation(float p, float t) {
    const double a1 = -8.497e-3;
    const double a2 = 3.472e-6;
    const double b1 = 0.0001835;
    const double b2 = -1.212e-10;
    const double c1 = 3.908e-4;
    const double c2 = -5.754e-7;

    double Rs = a1 * p + a2 * p * p + b1 * t + b2 * t * t + 
                c1 * p * t + c2 * p * t * t;
    return Rs;
}

extern "C" __global__ void kernel_entry(float* pressures, float* temperatures, double* solubilities, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float p = pressures[idx];
        float t = temperatures[idx];
        double Rs = standing_correlation(p, t);
        solubilities[idx] = Rs; // OOB write here
        solubilities[idx + 1] = Rs; // Out-of-bounds write: idx + 1
    }
}
