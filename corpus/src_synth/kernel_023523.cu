// task: 1D explicit Euler with periodic boundary conditions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input array of size N
// bounds: N > 0, N must be a multiple of blockDim.x
// launch: blockDim.x divides N

extern "C" __global__ void kernel_entry(float* u) {
    const int N = blockDim.x * gridDim.x;
    const float dt = 0.01f; // time step
    const float dx = 1.0f / (N - 1); // spatial step
    const float c = 1.0f; // wave speed

    __shared__ float u_sh[256];
    int idx = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with periodic boundary conditions
    if (idx < N) {
        u_sh[idx] = u[global_idx];
    }
    __syncthreads();

    // Compute updates using explicit Euler method
    float u_new;
    if (idx == 0) {
        u_new = u_sh[N - 1] + dt * c * (u_sh[1] - u_sh[N - 2]);
    } else if (idx == N - 1) {
        u_new = u_sh[0] + dt * c * (u_sh[1] - u_sh[N - 3]);
    } else {
        u_new = u_sh[idx] + dt * c * (u_sh[idx + 1] - u_sh[idx - 1]);
    }

    // Write result back to global memory
    if (idx < N) {
        u[global_idx + 1] = u_new; // OOB write here
    }
}
