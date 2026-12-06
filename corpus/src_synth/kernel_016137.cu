// task: Apply 3D implicit vertical diffusion solver using a tridiagonal matrix algorithm pre-step (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u[1:nz][ny][nx]: input/output array, nz x ny x nx grid
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nz / 256 + 1) * 256 x 1 x 1
extern "C" __global__ void kernel_entry(float* u, int nx, int ny, int nz, float alpha) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nz)) return;

    const int k = static_cast<int>(idx);
    const int j = 0; // fixed y index for 3D implicit vertical diffusion
    const int i = 0; // fixed x index for 3D implicit vertical diffusion

    if (k > 0 && k < nz - 1) {
        float temp = u[k * ny * nx + j * nx + i]; // Store the read value in a temporary variable
        u[k * ny * nx + j * nx + i] += alpha * (
            -u[(k - 1) * ny * nx + j * nx + i] +
            2.0f * temp -
            u[(k + 1) * ny * nx + j * nx + i]
        );
    }
}
