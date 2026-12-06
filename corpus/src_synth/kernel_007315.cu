// task: Calculate cell Reynolds number (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field (float pointer), rho: density (float)
// bounds: grid size is [nx, ny, nz], block size is [bx, by, bz]
// launch: 1D launch with grid stride loop

extern "C" __global__ void kernel_entry(float* u, float rho, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(nx * ny * nz)) {
        // Calculate cell Reynolds number
        float u_magnitude = 0.0f;
        for (int d = 0; d < 3; ++d) {
            int i = idx % nx;
            int j = (idx / nx) % ny;
            int k = idx / (nx * ny);
            long long offset = d * nx * ny * nz + i * ny * nz + j * nz + k;
            u_magnitude += u[offset] * u[offset];
        }
        // Remove __syncthreads() to introduce race condition
        // __syncthreads();
        u_magnitude = sqrtf(u_magnitude);
        float Re = u_magnitude * rho;
        // Store or use Re as needed
    }
}
