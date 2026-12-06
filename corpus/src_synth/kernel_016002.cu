// task: Compute 2D pressure tendency from vertical velocity and density (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* p_tendency, double* v_vert, double* rho, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y <= ny) { // Introduce OOB read vulnerability
        int idx = y * nx + x;
        p_tendency[idx] = v_vert[idx] * rho[idx];
    }
}
