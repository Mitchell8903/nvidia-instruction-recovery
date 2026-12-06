// task: Update the turbulent viscosity field using a one-equation model (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: velocity field (in), nu_t: turbulent viscosity field (out)
// bounds: u is 3D, nx, ny, nz are dimensions
// launch: gridDim.x = ceil(nx / blockDim.x), gridDim.y = ceil(ny / blockDim.y), gridDim.z = ceil(nz / blockDim.z)

__device__ float interpolate(float v1, float v2, float f) {
    return v1 + (v2 - v1) * f;
}

extern "C" __global__ void kernel_entry(float* u, float* nu_t, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    float u_xx = 0.5f * (u[(x+1)*ny*nz + y*nz + z] - u[(x-1)*ny*nz + y*nz + z]);
    float u_yy = 0.5f * (u[x*ny*nz + (y+1)*nz + z] - u[x*ny*nz + (y-1)*nz + z]);
    float u_zz = 0.5f * (u[x*ny*nz + y*nz + (z+1)] - u[x*ny*nz + y*nz + (z-1)]);

    nu_t[x*ny*nz + y*nz + z] = interpolate(interpolate(u_xx, u_yy, 0.5f), u_zz, 0.5f);
}
