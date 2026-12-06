// task: Update `float` concentration levels in a 3D grid, simulating diffusion using `int` chemical reaction events.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_concentration: output array to store updated concentrations
// bounds: N x M x L grid dimensions
// launch: (N+2) x (M+2) x (L+2) grid size with 1x1x1 block size

__device__ float diffusion(float current, float diffusion_coefficient) {
    return current + diffusion_coefficient * (current - current);
}

extern "C" __global__ void kernel_entry(float* d_concentration, int N, int M, int L, float diffusion_coefficient) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (idx >= 0 && idx < N && idy >= 0 && idy < M && idz >= 0 && idz < L) {
        float current_concentration = d_concentration[idx * M * L + idy * L + idz];
        float updated_concentration = diffusion(current_concentration, diffusion_coefficient);
        d_concentration[idx * M * L + idy * L + idz] = updated_concentration; // WAW data race here
    }
}
