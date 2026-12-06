// task: 1D FDM explicit for Burgers equation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input array of size N+2 with boundary conditions, dt: time step, dx: spatial step
// bounds: N >= 1, dt > 0, dx > 0
// launch: N threads per block, any grid size

__device__ float max_abs(float a, float b) {
    return fabsf(a) > fabsf(b) ? fabsf(a) : fabsf(b);
}

extern "C" __global__ void kernel_entry(float* u, float dt, float dx, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 || i == gridDim.x * blockDim.x - 1) return; // Boundary conditions handled elsewhere

    __shared__ float s_u[256];
    s_u[threadIdx.x] = u[i];
    __syncthreads();

    float upwind = max_abs(s_u[min(threadIdx.x + 1, 255)], s_u[max(threadIdx.x - 1, 0)]);
    float flux = 0.5f * (s_u[threadIdx.x] * s_u[threadIdx.x] / dx) - upwind * dt / dx;

    // Injected WAW race
    output[i] = i; // Plain non-atomic write instead of atomic operation
}
