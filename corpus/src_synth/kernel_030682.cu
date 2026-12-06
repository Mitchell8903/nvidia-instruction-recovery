// task: FEM 2D application of Dirichlet boundary conditions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u - input/output matrix, dirichlet_u - boundary values, x - grid size in x direction, y - grid size in y direction, bcc - boundary condition type
// bounds: 0 <= i < x, 0 <= j < y, dirichlet_u is of size (x+2)*(y+2)
// launch: GridDim(x/32+1, y/32+1), BlockDim(32, 32)

__device__ float apply_boundary_conditions(float u, int x, int y, const float* dirichlet_u, int i, int j, char bcc) {
    if (bcc == 'u') {
        if (i == 0 || i == x + 1 || j == 0 || j == y + 1) {
            return dirichlet_u[i * (y + 2) + j];
        }
    } else if (bcc == 'n') {
        if (i == 0 || i == x + 1 || j == 0 || j == y + 1) {
            return -dirichlet_u[i * (y + 2) + j];
        }
    }
    return u;
}

extern "C" __global__ void kernel_entry(float* u, const float* dirichlet_u, int x, int y, char bcc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (i >= 0 && i < x && j >= 0 && j < y) {
        u[j * (x + 2) + i] = apply_boundary_conditions(u[j * (x + 2) + i], x, y, dirichlet_u, i, j, bcc);
    }
}
