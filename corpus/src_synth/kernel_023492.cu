// task: 1D explicit Euler for Advection equation (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u_ptr: pointer to input/output array
// bounds: N > 0, u_ptr points to a valid memory location with at least N elements
// launch: grid stride loop, 1D block, variable grid size

__device__ double update(double u_left, double u_current, double u_right, double dt, double dx) {
    return u_current + dt * (u_left - 2.0 * u_current + u_right) / dx;
}

extern "C" __global__ void kernel_entry(double* u_ptr, int N, double dt, double dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx > 0 && idx < N - 1) {
        double u_left = u_ptr[idx - 1];
        double u_current = u_ptr[idx];
        double u_right = u_ptr[idx + 1];
        
        u_ptr[idx] = update(u_left, u_current, u_right, dt, dx);
    }
}
