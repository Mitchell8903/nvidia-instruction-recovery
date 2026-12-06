// task: Perform bond order parameter calculation for liquid-solid transition (float, spherical harmonics)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* charges, float* results, int num_atoms) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;

    float sum = 0.0f;
    for (int j = 0; j < num_atoms; ++j) {
        if (j == idx) continue;

        float dx = positions[idx] - positions[j];
        float dy = positions[idx + 1] - positions[j + 1]; // OOB WRITE
        float dz = positions[idx + 2] - positions[j + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared == 0.0f) continue;

        float distance = __fsqrt_rn(distance_squared);
        float charge_product = charges[idx] * charges[j];
        sum += charge_product / distance;
    }

    results[idx] = sum;
}
