// task: FDTD 3D update with a Ricker wavelet source (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridDim.x - number of cells in x direction, 
//         gridDim.y - number of cells in y direction,
//         gridDim.z - number of cells in z direction,
//         blockDim.x - block size in x direction,
//         blockDim.y - block size in y direction,
//         blockDim.z - block size in z direction,
//         dx - spatial step in x direction,
//         dy - spatial step in y direction,
//         dz - spatial step in z direction,
//         dt - time step,
//         source_pos_x - x position of the source,
//         source_pos_y - y position of the source,
//         source_pos_z - z position of the source,
//         source_time - current time for the Ricker wavelet,
//         p - pointer to the pressure field
// bounds: gridDim and blockDim are positive integers, dx, dy, dz, dt > 0
// launch: (gridDim.x + blockDim.x - 1) / blockDim.x threads in x direction
//        (gridDim.y + blockDim.y - 1) / blockDim.y threads in y direction
//        (gridDim.z + blockDim.z - 1) / blockDim.z threads in z direction

__device__ float ricker_wavelet(float time, float tau) {
    return (1.0f - 2.0f * M_PI * M_PI * time * time / (tau * tau)) * exp(-M_PI * M_PI * time * time / (tau * tau));
}

extern "C" __global__ void kernel_entry(
    int gridDim_x, 
    int gridDim_y, 
    int gridDim_z,
    int blockDim_x, 
    int blockDim_y, 
    int blockDim_z,
    float dx, 
    float dy, 
    float dz, 
    float dt, 
    int source_pos_x, 
    int source_pos_y, 
    int source_pos_z, 
    float source_time, 
    float* p) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridDim_x && y < gridDim_y && z < gridDim_z) {
        float source_distance = 
            (float)((x - source_pos_x) * (x - source_pos_x)) / dx / dx +
            (float)((y - source_pos_y) * (y - source_pos_y)) / dy / dy +
            (float)((z - source_pos_z) * (z - source_pos_z)) / dz / dz;
        if (source_distance <= 1.0f) {
            float wavelet = ricker_wavelet((float)x * dt, 2.5f * sqrt(source_distance));
            p[z * gridDim_x * gridDim_y + y * gridDim_x + x] = wavelet; // Removed atomicAdd
        }
    }

    __syncthreads();
}
