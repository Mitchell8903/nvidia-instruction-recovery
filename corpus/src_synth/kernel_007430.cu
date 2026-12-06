// task: Compute the pressure coefficient distribution on an airfoil surface (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u (input): velocity at each point on the airfoil, float*
//         rho (input): density of air, float
//         gamma (input): specific heat ratio, float
//         dpdx (output): pressure coefficient distribution, float*
// bounds: 0 <= i < nx * ny
// launch: gridDim.x * blockDim.x = nx * ny

__device__ float pressureCoefficient(float u, float rho, float gamma) {
    return (2.0f * u * u / (rho * gamma)) - 1.0f;
}

extern "C" __global__ void kernel_entry(float* u, float rho, float gamma, float* dpdx, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(nx * ny)) {
        return;
    }
    
    long long x = idx % nx;
    long long y = idx / nx;
    
    // Bounds check for neighboring points
    if (x > 0 && y > 0 && x < nx - 1 && y < ny - 1) {
        float u_avg = (u[idx] + u[idx - 1] + u[idx + nx] + u[idx + nx - 1]) / 4.0f;
        dpdx[idx] = pressureCoefficient(u_avg, rho, gamma);
    } else {
        dpdx[idx] = 0.0f; // Boundary condition
    }
}
