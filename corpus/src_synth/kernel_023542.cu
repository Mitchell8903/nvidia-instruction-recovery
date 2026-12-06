// task: 1D FDM explicit for Burgers equation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u0: input array of size n
//         u1: output array of size n
//         dx: grid spacing
//         dt: time step
// bounds: n > 0, dx > 0, dt > 0
// launch: (n/256 + 1) * 256 threads in a 1D block

__device__ double burgers_update(double u_i, double u_ip1, double u_im1, double dx, double dt) {
    return u_i - (dt / dx) * (0.5 * (u_i * u_i + u_ip1 * u_ip1) - 0.5 * (u_i * u_im1 + u_ip1 * u_im1));
}

extern "C" __global__ void kernel_entry(double* u0, double* u1, int n, double dx, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double u_i = u0[i];
        double u_ip1 = i <= n - 1 ? u0[i + 1] : u0[n]; // Periodic boundary condition, out-of-bounds read
        double u_im1 = i > 0 ? u0[i - 1] : u0[-1]; // Periodic boundary condition, out-of-bounds read
        u1[i] = burgers_update(u_i, u_ip1, u_im1, dx, dt);
    }
}
