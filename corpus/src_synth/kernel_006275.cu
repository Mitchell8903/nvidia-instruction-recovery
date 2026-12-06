// task: Compute strain rate tensor in material point method (float, velocity gradient from interpolated grid)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocity_gradient, float* strain_rate_tensor, const int nx, const int ny, const int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        const int i = static_cast<int>(idx);
        const int j = static_cast<int>(idy);
        const int k = static_cast<int>(idz);

        const float v0 = velocity_gradient[i * ny * nz + j * nz + k];
        const float v1 = velocity_gradient[(i + 1) * ny * nz + j * nz + k];
        const float v2 = velocity_gradient[i * ny * nz + (j + 1) * nz + k];
        const float v3 = velocity_gradient[i * ny * nz + j * nz + (k + 1)];

        const float dvdx = v1 - v0;
        const float dudy = v2 - v0;
        const float dvdz = v3 - v0;

        strain_rate_tensor[idx * ny * nz + idy * nz + idz] = dvdx; // Remove __syncthreads() here
        strain_rate_tensor[(idx + nx) * ny * nz + (idy + ny) * nz + (idz + nz)] = dudy;
        strain_rate_tensor[(idx + 2 * nx) * ny * nz + (idy + 2 * ny) * nz + (idz + 2 * nz)] = dvdz;
    }
}
