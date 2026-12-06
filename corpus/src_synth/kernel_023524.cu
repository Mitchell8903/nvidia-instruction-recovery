// task: 1D explicit Euler with periodic boundary conditions (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input/output array of size n
// bounds: n > 0, stride >= 1
// launch: gridDim.x * blockDim.x >= n / stride

__device__ double compute_next(double u_i, double u_ip1, double dt, double dx) {
    return u_i + dt * (u_ip1 - u_i) / dx;
}

extern "C" __global__ void kernel_entry(double* u, int n, double dt, double dx, int stride) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(n)) return;

    double u_ip1 = u[(i + 1) % n];
    double next_u = compute_next(u[i], u_ip1, dt, dx);
    
    u[i + 1] = next_u;  // oob write
}
