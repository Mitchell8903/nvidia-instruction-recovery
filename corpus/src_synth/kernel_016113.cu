// task: Compute 2D absolute vorticity on a beta-plane (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: input velocity u component, double pointer to device memory
// bounds: u is assumed to be allocated with dimensions [n+2][m+2]
// launch: grid dim (x, y) = ((n+1)/blockDim.x + 1, (m+1)/blockDim.y + 1), block dim (x, y) = (blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(double* u, double* vorticity, long n, long m, double beta) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < n + 1 && y >= 1 && y < m + 1) {
        const int idx = y * (n + 2) + x;
        const double u_left = u[idx - 1]; // out-of-bounds read
        const double u_right = u[idx + 1];
        const double u_top = u[idx - n - 2];
        const double u_bottom = u[idx + n + 2];

        const double vorticity_val = (u_bottom - u_top) / (2.0 * beta) - (u_right - u_left) / (2.0);

        vorticity[idx] = vorticity_val;
    }
}
