// task: Calculate solvent accessible surface area (SASA) for macromolecules (float, probe sphere)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_coords, float* d_radius, float* d_sasa, int num_points, float probe_radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float sasa_sum = 0.0f;
    for (int j = 0; j < num_points; ++j) {
        if (j == idx) continue;

        float dx = d_coords[idx * 3] - d_coords[j * 3];
        float dy = d_coords[idx * 3 + 1] - d_coords[j * 3 + 1];
        float dz = d_coords[idx * 3 + 2] - d_coords[j * 3 + 2];
        float dist = sqrt(dx * dx + dy * dy + dz * dz);
        
        if (dist < d_radius[idx] + d_radius[j]) {
            sasa_sum += probe_radius * probe_radius;
        }
    }

    // Missing __syncthreads() here
    d_sasa[idx] = sasa_sum;  // Race condition with the write above
}
