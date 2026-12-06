// task: Apply sponge layer boundary conditions to damp waves (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void clamp(float& value) {
    if (value < 0.f) value = 0.f;
    else if (value > 1.f) value = 1.f;
}

extern "C" __global__ void kernel_entry(float* u, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 2 || idx >= n - 2) return; // Boundary condition

    float diff = u[idx - 1] - u[idx]; // Out-of-bounds read here
    float damp = fminf(0.5f, fmaxf(-0.5f, diff));

    u[idx] += damp * (u[idx - 2] - 2.f * u[idx] + u[idx + 2]);
}
