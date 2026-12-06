// task: Determine `float` ocean turbulent kinetic energy dissipation rate.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: velocity field in x direction (float), v: velocity field in y direction (float), w: velocity field in z direction (float)
// bounds: grid dimensions are positive integers, u, v, and w are allocated with appropriate padding for boundary conditions
// launch: <grid_dim> = ((<grid_size_x> + 1) / <block_size_x>, (<grid_size_y> + 1) / <block_size_y>, (<grid_size_z> + 1) / <block_size_z>), <block_dim> = (<block_size_x>, <block_size_y>, <block_size_z>)

__device__ float computeDissipation(float u, float v, float w) {
    return u * u + v * v + w * w;
}

extern "C" __global__ void kernel_entry(float* dissipation, const float* u, const float* v, const float* w, int grid_size_x, int grid_size_y, int grid_size_z) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long j = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long k = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (i < 0 || i >= grid_size_x - 1 || j < 0 || j >= grid_size_y - 1 || k < 0 || k >= grid_size_z - 1) {
        return;
    }

    float u_val = u[i * grid_size_y * grid_size_z + j * grid_size_z + k];
    float v_val = v[i * grid_size_y * grid_size_z + j * grid_size_z + k];
    float w_val = w[i * grid_size_y * grid_size_z + j * grid_size_z + k];

    dissipation[i * grid_size_y * grid_size_z + j * grid_size_z + k] = computeDissipation(u_val, v_val, w_val);
}
