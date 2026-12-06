// task: Apply mixed boundary conditions using a weighted average of Dirichlet and Neumann (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u - input/output array, Nx x Ny
// bounds: Nx > 0, Ny > 0
// launch: Nx * Ny threads
extern "C" __global__ void kernel_entry(float* u) {
    const int Ni = gridDim.x * blockDim.x;
    const int Nj = gridDim.y * blockDim.y;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < Ni && j < Nj) {
        const int idx = i + j * Ni;
        float u_new = u[idx];

        if (i == 0) { // left boundary
            u_new = 0.5f * u[idx] + 0.5f * (u[idx + 1]);
        } else if (i == Ni - 1) { // right boundary
            u_new = 0.5f * u[idx] + 0.5f * (u[idx - 1]);
        }

        if (j == 0) { // bottom boundary
            u_new = 0.5f * u[idx] + 0.5f * (u[idx + Ni]);
        } else if (j == Nj - 1) { // top boundary
            u_new = 0.5f * u[idx] + 0.5f * (u[idx - Ni]);
        }

        u[idx] = u_new; // WAW race: multiple threads can write to the same u[idx]
    }
}
