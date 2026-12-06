// task: Crank-Nicolson implicit solve for 1D Heat equation (Tridiagonal solve, float)
// injection_type: oob_read

// args:   dt: time step; dx: spatial step; alpha: diffusion coefficient; u: input/output temperature field
// bounds: u has at least n elements, where n is a multiple of blockDim.x and gridDim.x
// launch: gridDim.x * blockDim.x must be equal to the size of u

#include <cuda_runtime.h>

__device__ float tridiagonal_solve(float a, float b, float c, float d) {
    // TDMA coefficients and right-hand side
    const float bet = 1.0f / b;
    float p, q;
    
    p = -c * bet;
    q = (d - a * bet) * bet;
    
    return q;
}

extern "C" __global__ void kernel_entry(float dt, float dx, float alpha, float* u) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long nx = gridDim.x * blockDim.x;
    
    // Boundary conditions
    if (idx == 0) {
        u[0] = u[1];
    } else if (idx == nx - 1) {
        u[nx - 1] = u[nx - 2];
    }
    
    __syncthreads();
    
    // Crank-Nicolson tridiagonal solve
    const float h2 = dx * dx;
    const float gamma = alpha * dt / (2.0f * h2);
    const float a = gamma;
    const float b = 1.0f + 2.0f * gamma;
    const float c = -gamma;
    
    // Out-of-bounds read introduced here
    const float d = u[idx];
    const float d_prev = u[idx] - gamma * (u[idx + 1] - u[idx - 1]);
    
    u[idx] = tridiagonal_solve(a, b, c, d);
    u[idx] += d_prev; // Adjust for Crank-Nicolson
    
    __syncthreads();
}
