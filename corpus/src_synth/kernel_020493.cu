// task: Evaluate the exchange-correlation potential V_xc(r) = d(rho * epsilon_xc)/drho on a grid, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rho: charge density grid (double), dx: grid spacing (double)
// bounds: rho is a 3D grid of size (nx, ny, nz) with periodic boundary conditions
// launch: grid stride loop over x, y, z

__device__ double epsilon_xc(double rho) {
    // Simplified exchange-correlation functional for demonstration
    return 0.5 * rho;
}

extern "C" __global__ void kernel_entry(const double* rho, double* V_xc, int nx, int ny, int nz, double dx) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                    (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;
    
    if (idx < nx * ny * nz) {
        double rho_val = rho[idx];
        double V_xc_val = epsilon_xc(rho_val);
        
        // Gradient calculation
        double grad_rho = 0.0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    long long neighbor_idx = idx + dx * nx * ny + dy * nx + dz + 1; // oob read
                    double neighbor_rho = rho[neighbor_idx];
                    grad_rho += neighbor_rho - rho_val;
                }
            }
        }
        
        V_xc[idx] = V_xc_val * grad_rho / dx;
    }
}
