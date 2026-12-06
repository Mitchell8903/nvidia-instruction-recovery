// task: Compute particle density for 2D SPH simulations using `half` precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n particles (int), positions (float*), densities (float*), h (float), mass (float)
// bounds: n > 0, positions[2*n] is valid, densities[n] is valid
// launch: grid-stride loop over n

extern "C" __global__ void kernel_entry(int n, float* positions, float* densities, float h, float mass) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // WAW race vulnerability: remove atomicAdd to create a write-after-write conflict
    float density = 0.0f;
    for (int j = 0; j < n; ++j) {
        float dx = positions[2*j] - positions[2*idx];
        float dy = positions[2*j+1] - positions[2*idx+1];
        float dist2 = dx*dx + dy*dy;
        if (dist2 <= h*h && dist2 > 0.0f) {
            density += mass * (h * h - dist2) / (3.14159265358979323846 * h * h * dist2);
        }
    }

    // Remove if (threadIdx.x == 0) guard to ensure multiple threads write to the same address
    densities[idx] = density;
}
