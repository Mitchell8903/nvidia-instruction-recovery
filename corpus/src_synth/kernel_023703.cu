// task: Multigrid smoother with Red-Black Gauss-Seidel for odd points (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input/output array, Nx: grid size in x, Ny: grid size in y
// bounds: 0 <= i < Nx, 0 <= j < Ny, with even indices ignored
// launch: (Nx/2+1) * (Ny/2), (1,1)
extern "C" __global__ void kernel_entry(float* u, int Nx, int Ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Nx * Ny / 4) return;

    const int i = 2 * idx % Nx; // even x index
    const int j = 2 * idx / Nx; // even y index

    if (i == 0 || i == Nx - 1 || j == 0 || j == Ny - 1) return; // boundary condition

    __syncthreads();

    float u_new = 0.25f * (u[(j + 1) * Nx + i] + u[j * Nx + i + 1] +
                           u[(j - 1) * Nx + i] + u[j * Nx + i - 1]);

    __syncthreads();

    if (fabsf(u_new - u[j * Nx + i]) > 1e-6f) {
        u[j * Nx + i] = u_new; // WAW race here
    }
}
