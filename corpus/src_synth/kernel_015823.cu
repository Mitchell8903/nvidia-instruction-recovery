// task: Calculate `float` ocean turbulent kinetic energy production.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_energy_production(float u, float v, float w) {
    return 0.5f * (u * u + v * v + w * w);
}

extern "C" __global__ void kernel_entry(float* output, const float* u, const float* v, const float* w,
                                        int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int iz = idx / (nx * ny);
    int iy = (idx / nx) % ny;
    int ix = idx % nx;

    float energy = 0.0f;
    for (int k = -1; k <= 1; ++k) {
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                int iz2 = iz + k;
                int iy2 = iy + j;
                int ix2 = ix + i;

                if (iz2 >= 0 && iz2 < nz && iy2 >= 0 && iy2 < ny && ix2 >= 0 && ix2 < nx) {
                    energy += calculate_energy_production(u[iz2 * nx * ny + iy2 * nx + ix2],
                                                        v[iz2 * nx * ny + iy2 * nx + ix2],
                                                        w[iz2 * nx * ny + iy2 * nx + ix2]);
                }
            }
        }
    }

    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence

    output[idx] = energy;
}
