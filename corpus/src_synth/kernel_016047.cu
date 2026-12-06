// task: Apply 3D implicit diffusion step for vertical mixing (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input/output grid data (float*), nx: grid size x, ny: grid size y, nz: grid size z, dt: time step (float)
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: 1D grid with blockDim.x threads per block

extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz, float dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    const int i = idx % nx;
    const int j = (idx / nx) % ny;
    const int k = idx / (nx * ny);

    __shared__ float s_data[3];

    // Load data into shared memory
    long long linearIdx = k * nx * ny + j * nx + i - 1;
    if (i > 0 && linearIdx >= 0) s_data[0] = data[linearIdx];
    else s_data[0] = 0.0f;

    linearIdx = k * nx * ny + j * nx + i + 1;
    if (i < nx - 1 && linearIdx < nx * ny * nz) s_data[1] = data[linearIdx];
    else s_data[1] = 0.0f;

    linearIdx = k * nx * ny + j * nx + i;
    if (linearIdx >= 0) s_data[2] = data[linearIdx];
    else s_data[2] = 0.0f;

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    // Apply implicit diffusion step
    float laplacian = s_data[1] - 2 * s_data[2] + s_data[0];
    data[idx] += dt * laplacian;
}
