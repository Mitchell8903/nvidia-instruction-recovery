// task: Calculate long-range Coulombic energy correction (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x, y, z: coordinates of particles (float)
// bounds: gridDim.x * blockDim.x >= numParticles
// launch: 1D block with at least one thread per particle

extern "C" __global__ void kernel_entry(float* x, float* y, float* z, int* charges, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int j = 0; j < gridDim.x * blockDim.x; ++j) {
        if (j != idx) {
            const float dx = x[j] - x[idx];
            const float dy = y[j] - y[idx];
            const float dz = z[j] - z[idx];
            const float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0f) {
                sum += charges[idx] * charges[j] / sqrt(r2);
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    if (threadIdx.x == 0) {
        atomicAdd(result, sum);
    }
}
