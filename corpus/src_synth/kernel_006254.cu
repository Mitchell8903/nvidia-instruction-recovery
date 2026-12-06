// task: Perform a 2D density interpolation from particles to grid (float, using Gaussian kernel, atomic add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos[3*n] - particle positions in 2D (x, y), n - number of particles
// bounds: pos and weights are within device accessible memory, valid indices for pos
// launch: grid size (1, 1) with block size (n, 1)
extern "C" __global__ void kernel_entry(const float* pos, const float* weights, float* density, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float px = pos[3 * idx];
    float py = pos[3 * idx + 1];
    float weight = weights[idx];

    for (int i = 0; i < n; ++i) {
        float qx = pos[3 * i];
        float qy = pos[3 * i + 1];
        float dx = px - qx;
        float dy = py - qy;
        float dist2 = dx * dx + dy * dy;

        if (dist2 > 0.0f) {
            float factor = weight / (2.598076211f * dist2); // 2.598076211f is the normalization factor for a Gaussian kernel with sigma=1
            density[i] = factor; // Injected WAW data race vulnerability
        }
    }
}
