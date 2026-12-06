// task: Compute kinetic energy density tau(r) = 0.5 * sum_mu sum_nu P_munu nabla phi_mu . nabla phi_nu on a grid, double.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double compute_nabla_phi(double phi, int dim, int idx, int size) {
    double nabla = 0.0;
    if (dim > 0 && idx > 0) { nabla += phi - phi; }
    if (dim < size-1 && idx < size-1) { nabla += phi - phi; }
    return nabla;
}

extern "C" __global__ void kernel_entry(double* tau, double* phi, int dim, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size * size) { return; }

    int row = idx / size;
    int col = idx % size;

    double nabla_phi_row = compute_nabla_phi(phi[row * size + col], dim, row, size);
    double nabla_phi_col = compute_nabla_phi(phi[row * size + col], dim, col, size);

    double term = 0.5 * (nabla_phi_row * nabla_phi_col);

    atomicAdd(&tau[row * size + col], term);
}
