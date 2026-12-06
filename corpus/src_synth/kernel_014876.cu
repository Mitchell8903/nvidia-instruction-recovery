// task: Compute U(1) plaquette values on a lattice (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *U, double *result, int Lx, int Ly) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Lx * Ly) return;

    const int x = idx % Lx;
    const int y = idx / Lx;

    // Bounds check for plaquette
    if (x < Lx - 1 && y < Ly - 1) {
        double a = U[(y + 0) * Lx + (x + 0)];
        double b = U[(y + 0) * Lx + (x + 1)];
        double c = U[(y + 1) * Lx + (x + 1)];
        double d = U[(y + 1) * Lx + (x + 0)];

        if (threadIdx.x < blockDim.x - 1) {
            __syncthreads();
        }

        result[idx] = a * b * c * d;
    } else {
        result[idx] = 0.0; // Boundary plaquette
    }
}
