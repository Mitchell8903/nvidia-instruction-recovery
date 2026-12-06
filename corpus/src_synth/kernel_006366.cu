// task: Compute pressure for SPH using Tait's equation of state (float, `P = B * ((rho/rho0)^gamma - 1)`)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *rho, float *P, float rho0, float B, float gamma) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    float density = rho[idx];
    if (density <= 0.0f || rho0 <= 0.0f || B <= 0.0f || gamma <= 1.0f) {
        P[idx] = -1.0f; // Indicate invalid input
        return;
    }

    float ratio = density / rho0;
    float pressure = B * (pow(ratio, gamma) - 1.0f);

    // Injected out-of-bounds write vulnerability
    P[idx + 1] = pressure; // Shift index by +1
}
