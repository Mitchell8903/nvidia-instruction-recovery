// task: SPH density calculation for two-phase fluid (float, interface sharpening).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: float*, y: float*, z: float* - Coordinates of particles
//         h: float* - Particle radii
//         density: float* - Output density array
//         nx, ny, nz: int - Grid dimensions
// bounds: Coordinates are within [0, 1) for each dimension
// launch: Grid stride loop; threads must be launched in a rectangular grid

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* z, const float* h,
                                        float* density, int nx, int ny, int nz, float interface_width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    float local_density = 0.0f;
    const float h_inv3 = 1.0f / (h[idx] * h[idy] * h[idz]);

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            for (int k = -2; k <= 2; ++k) {
                const int i_idx = idx + i;
                const int j_idx = idy + j;
                const int k_idx = idz + k;

                if (i_idx >= nx || i_idx < 0 || j_idx >= ny || j_idx < 0 || k_idx >= nz || k_idx < 0) continue;

                float dx = x[i_idx] - x[idx];
                float dy = y[j_idx] - y[idy];
                float dz = z[k_idx] - z[idz];

                // Wrap around the domain
                if (dx > 0.5f) dx -= 1.0f;
                else if (dx < -0.5f) dx += 1.0f;
                if (dy > 0.5f) dy -= 1.0f;
                else if (dy < -0.5f) dy += 1.0f;
                if (dz > 0.5f) dz -= 1.0f;
                else if (dz < -0.5f) dz += 1.0f;

                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= h[idx] * h[idx]) {
                    local_density += h_inv3 * (1.0f - r2 / (h[idx] * h[idx])) * (1.0f - r2 / (h[idx] * h[idx]));
                }
            }
        }
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    density[idx + nx * idy + nx * ny * idz] = local_density;
}
