// task: Propagate particle through multiple scattering layers (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to input particle positions and directions, n_particles: number of particles, layers: pointer to layer thicknesses, n_layers: number of layers
// bounds: n_particles > 0, n_layers > 0, max(layer thickness) <= 1.0 (normalized)
// launch: min(gridSize.x) >= ceil(n_particles / blockDim.x), min(blockDim.x) <= 256

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float* layers, int n_layers) {
    const int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= n_particles) return;

    float* pos_dir = &particles[particle_idx * 4];
    for (int layer_idx = 0; layer_idx < n_layers; ++layer_idx) {
        float layer_thickness = layers[layer_idx];
        if (pos_dir[2] + layer_thickness <= 1.0f) {
            pos_dir[2] += layer_thickness;
        } else {
            // Scattering logic here
            break;
        }
    }
}
