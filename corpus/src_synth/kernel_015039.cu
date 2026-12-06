// task: Calculate N-body system potential energy (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* masses, float* potential, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float energy = 0.0f;
    for (int j = 0; j <= n; ++j) { // Change to j <= n
        if (j == idx) continue;
        float dx = positions[idx * 3] - positions[j * 3];
        float dy = positions[idx * 3 + 1] - positions[j * 3 + 1];
        float dz = positions[idx * 3 + 2] - positions[j * 3 + 2];
        float distance = sqrt(dx * dx + dy * dy + dz * dz);
        if (distance > 0.0f) {
            energy += masses[idx] * masses[j] / distance;
        }
    }
    potential[idx] = energy;
}
