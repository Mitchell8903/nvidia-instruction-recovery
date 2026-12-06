// task: Radial Basis Function interpolation 3D (Gaussian basis, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input 3D grid of floats, size (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: grid stride loop over x, y, z dimensions

extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Ensure bounds
    int x = static_cast<int>(idx % nx);
    int y = static_cast<int>((idx / nx) % ny);
    int z = static_cast<int>(idx / (nx * ny));

    // Gaussian kernel parameters
    float h = 1.0f; // bandwidth

    // Initialize interpolated value
    float interpolated_value = 0.0f;

    // Grid stride loop over all points in the grid
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            for (int k = -2; k <= 2; ++k) {
                int nx_i = x + i;
                int ny_j = y + j;
                int nz_k = z + k;

                // Bounds check
                if (nx_i >= 0 && nx_i < nx && ny_j >= 0 && ny_j < ny && nz_k >= 0 && nz_k < nz) {
                    float distance = sqrtf((i * i) + (j * j) + (k * k));
                    interpolated_value += data[(nz_k + 1) * nx * ny + ny_j * nx + nx_i] * exp(-distance * distance / (2.0f * h * h)); // Out-of-bounds read
                }
            }
        }
    }

    // Store the interpolated value back to global memory
    data[idx] = interpolated_value;
}
