// task: CEM calculate electric dipole field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos [3] - position of the point where the field is calculated
// bounds: pos must be within a grid cell, grid size must be multiples of 2
// launch: 1D block with 2 threads per block
extern "C" __global__ void kernel_entry(const float* charges, const float* positions, const float* pos, float* field, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    const float x0 = pos[0], y0 = pos[1], z0 = pos[2];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int i = 0; i <= n; ++i) { // Change from < to <=
        const float x = positions[i * 3 + 0];
        const float y = positions[i * 3 + 1];
        const float z = positions[i * 3 + 2];
        const float q = charges[i];

        // Calculate vector from charge to point
        float dx = x - x0;
        float dy = y - y0;
        float dz = z - z0;

        // Distance squared and inverse distance cubed
        float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 == 0.0f) continue; // Skip self-interaction
        float inv_dist6 = (1.0f / dist2) * (1.0f / dist2);
        float inv_dist3 = sqrt(inv_dist6);

        // Add to field components
        fx += q * dx * inv_dist3;
        fy += q * dy * inv_dist3;
        fz += q * dz * inv_dist3;
    }

    field[idx] = (float)sqrt(fx * fx + fy * fy + fz * fz);
}
