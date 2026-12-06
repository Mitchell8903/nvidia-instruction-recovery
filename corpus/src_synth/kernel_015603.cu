// task: Compute `float` net latent heat flux for a land grid cell.
// injection_type: safe

#include <cuda_runtime.h>

// args:   h_out: output array to store net latent heat flux
// bounds: 0 <= i, j < nx, ny; 0 <= k < nz
// launch: (nx + 255) / 256, (ny + 255) / 256, nz

__device__ float compute_latent_heat(float t_surface, float t_air, float q_vapor, float c_p, float latent_heat) {
    return (t_surface - t_air) * c_p * q_vapor * latent_heat;
}

extern "C" __global__ void kernel_entry(float* h_out, const float* h_t_surface, const float* h_t_air, const float* h_q_vapor, const float* h_c_p, const float* h_latent_heat, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    long long idx = ((long long)k * ny + j) * nx + i;
    h_out[idx] = compute_latent_heat(h_t_surface[idx], h_t_air[idx], h_q_vapor[idx], h_c_p[k], h_latent_heat[k]);
}
