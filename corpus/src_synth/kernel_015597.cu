// task: Compute 2D `float` finite volume flux calculation for a conserved variable.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: conserved variable array [in], dx: spatial step size [in], dt: time step size [in], n: number of grid points [in]
// bounds: u[0:n] is valid, dx > 0, dt > 0
// launch: block size (16, 16), grid size (n/16 + 1, 1)
extern "C" __global__ void kernel_entry(float* u, float dx, float dt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n - 1) return;

    float flux_l = 0.5f * (u[i] + u[i + 1]) - 0.5f * dx * (u[i + 1] - u[i]);
    // __syncthreads();  // Removed synchronization barrier

    flux_l += dt / dx * (flux_l - u[i]);
    __syncthreads();

    if (threadIdx.x == 0) {
        u[i] = u[i] - dt * (flux_l - u[i]) / dx;
    }
}
