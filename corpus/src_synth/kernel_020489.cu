// task: Evaluate first derivatives of basis functions (dphi/dx, dphi/dy, dphi/dz) at a grid point, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x, y, z - coordinates of the grid point
// bounds: 0 <= x < Nx, 0 <= y < Ny, 0 <= z < Nz
// launch: Nx * Ny * Nz threads, each thread processes one grid point (x, y, z)

__device__ float dphi_dx(float x) {
    // Example basis function derivative in x direction
    return 2.0f * x - 1.0f;
}

__device__ float dphi_dy(float y) {
    // Example basis function derivative in y direction
    return 3.0f * y + 2.0f;
}

__device__ float dphi_dz(float z) {
    // Example basis function derivative in z direction
    return -1.5f * z + 0.5f;
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output_dphi_dx, 
    float* output_dphi_dy, 
    float* output_dphi_dz, 
    int Nx, 
    int Ny, 
    int Nz) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Nx * Ny * Nz) return;

    int x = idx % Nx;
    int y = (idx / Nx) % Ny;
    int z = idx / (Nx * Ny);

    float dx = dphi_dx(x);
    float dy = dphi_dy(y);
    float dz = dphi_dz(z);

    if (threadIdx.x < 32) {
        __syncthreads();
    }

    output_dphi_dx[idx] = dx;
    output_dphi_dy[idx] = dy;
    output_dphi_dz[idx] = dz;
}
