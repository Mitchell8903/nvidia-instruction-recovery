// task: FDM explicit scheme for a 1D grid, using a simple forward difference for derivatives (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_in [input array of float values], dt [time step size as float], dx [space step size as float], n [number of elements in the grid]
// bounds: n > 0, dt > 0.0f, dx > 0.0f
// launch: (n + blockDim.x - 1) / blockDim.x, 1

__device__ float derivative(float* u_in, int idx, int n, float dx) {
    if (idx == 0) return (u_in[1] - u_in[0]) / dx;
    else if (idx == n - 1) return (u_in[n - 1] - u_in[n - 2]) / dx;
    else return (u_in[idx + 1] - u_in[idx - 1]) / (2.0f * dx);
}

extern "C" __global__ void kernel_entry(float* u_out, float* u_in, float dt, float dx, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    __shared__ float s_u[256];
    int s_idx = threadIdx.x;
    if (s_idx < 256) {
        s_u[s_idx] = u_in[idx];
    }

    // Removed the syncthreads here
    // __syncthreads();

    float du = derivative(s_u, s_idx, 256, dx);
    u_out[idx] = u_in[idx] + dt * du;

    // Added the syncthreads here
    __syncthreads();
}
