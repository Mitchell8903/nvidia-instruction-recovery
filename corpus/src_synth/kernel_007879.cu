// task: Compute particle density using a specific `float` kernel stored in constant memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *density, float *positions, const float *kernel, int nparticles, int resolution, float h
// bounds: positions are in [0, 1) for each dimension, kernel is indexed by (int)((x/h + 0.5f) * resolution)
// launch: block size of at least 256, grid size depends on nparticles and resolution

__constant__ float d_kernel[256]; // Assuming a maximum kernel resolution of 16 for simplicity

extern "C" __global__ void kernel_entry(float *density, const float *positions, int nparticles, int resolution) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nparticles) return;

    density[idx] = 0.0f;
    for (int i = 0; i < resolution; ++i) {
        float dx = positions[3 * idx] - i / static_cast<float>(resolution);
        int k_idx = static_cast<int>((dx + 0.5f) * resolution);
        if (k_idx >= 0 && k_idx < resolution) {
            density[idx] += d_kernel[k_idx];
        }
    }
}
