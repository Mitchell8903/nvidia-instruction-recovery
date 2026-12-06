// task: Drug absorption model (float, Fick's law, 1D diffusion)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   c0 - concentration at t=0, N - grid size, dx - spatial step, dt - time step, D - diffusion coefficient
// bounds: N >= 2, dx > 0, dt > 0, D > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(const float* c0, float* c1, int N, float dx, float dt, float D) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0 || idx == N - 1) return; // Boundary conditions

    const float ddx2 = dx * dx;
    const float alpha = D * dt / ddx2;

    c1[idx] = c0[idx] + alpha * (c0[idx + 1] - 2.0f * c0[idx] + c0[idx - 1]); // Removed __syncthreads()
}
