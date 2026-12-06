// task: Update float salp positions using varying coefficient c1 over iterations
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, const float* coefficients, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_particles) return; // Out-of-bounds read vulnerability

    float c1 = coefficients[idx];
    positions[idx] += c1 * 0.01f; // Example update logic
}
