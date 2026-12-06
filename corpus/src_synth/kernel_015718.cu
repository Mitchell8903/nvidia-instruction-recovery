// task: Compute `float` ocean current from geostrophic balance with density gradients.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u_out(float*): output array for computed ocean currents, h(float*): bathymetry data, rho(float*): density gradient data, dx(float): grid spacing in x-direction, dy(float): grid spacing in y-direction, nx(int): number of grid points in x-direction, ny(int): number of grid points in y-direction
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (blockSizeX * blockIdx.x + threadIdx.x) < nx and (blockSizeY * blockIdx.y + threadIdx.y) < ny

__device__ float geostrophic_balance(float h, float rho, float dx, float dy) {
    return -(rho / (2 * M_PI)) * ((1 / h) * (dy / dx));
}

extern "C" __global__ void kernel_entry(float* u_out, const float* h, const float* rho, float dx, float dy, int nx, int ny) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx && idy < ny) {
        u_out[idx * ny + idy] = geostrophic_balance(h[idx * ny + idy], rho[idx * ny + idy], dx, dy);
    }

    // Injected WAW race
    __shared__ float shared_u_out[32][32];
    int local_id = threadIdx.y * blockDim.x + threadIdx.x;
    if (local_id < nx && local_id < ny) {
        shared_u_out[threadIdx.y][threadIdx.x] = u_out[local_id * ny + local_id]; // Non-atomic write
    }
}
