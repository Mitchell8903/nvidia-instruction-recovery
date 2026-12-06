// task: Compute one-electron kinetic energy integrals (Gaussian basis, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1, q1, r1: coordinates of first atom center
//         p2, q2, r2: coordinates of second atom center
//         exp1, exp2: exponentials for Gaussian basis functions
//         coeff1, coeff2: coefficients for Gaussian basis functions
//         n1, n2: number of basis functions per atom
// bounds: p1, q1, r1, p2, q2, r2 are within [-10, 10]
// launch: gridDim.x = n1 * n2, blockDim.x = warpSize (32)
extern "C" __global__ void kernel_entry(float* output,
                                      float p1, float q1, float r1,
                                      float p2, float q2, float r2,
                                      float exp1, float exp2,
                                      float coeff1, float coeff2,
                                      int n1, int n2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 * n2) return;

    const int i = idx / n2;
    const int j = idx % n2;

    // Compute distance squared between centers
    float dx = p1 - p2;
    float dy = q1 - q2;
    float dz = r1 - r2;
    float dist_sq = dx * dx + dy * dy + dz * dz;

    // Compute exponentials and coefficients products
    float exp_term = (exp1 + exp2) / dist_sq;
    float coeff_product = coeff1 * coeff2;

    // Compute kinetic energy integral
    float kinetic_energy = 0.5f * (exp_term * coeff_product) * (1.0f / dist_sq - exp_term);

    // Write result to output array
    output[idx] = kinetic_energy;  // Injected oob_read here by shifting index +1
    output[idx + 1] = kinetic_energy;  // Out-of-bounds write, will be detected by CS memcheck
}
