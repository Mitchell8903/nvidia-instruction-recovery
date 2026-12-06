// task: Calculate flux across cell interfaces using central difference (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u - input array of double values, size N+1
// bounds: N >= 0
// launch: gridDim.x * blockDim.x = N + 1

__device__ double calculate_flux(double* u, long long i) {
    const long long N = gridDim.x * blockDim.x - 1;
    if (i < 0 || i > N) return 0.0; // Bounds check
    if (i == 0) return (u[i + 1] - u[i]) / 2.0; // Left boundary condition
    if (i == N) return (u[i] - u[i - 1]) / 2.0; // Right boundary condition
    return (u[i + 1] - u[i - 1]) / 2.0; // Central difference for interior points
}

extern "C" __global__ void kernel_entry(double* flux, double* u) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    flux[i] = calculate_flux(u, i); // Removed the if (threadIdx.x == 0) guard
}
