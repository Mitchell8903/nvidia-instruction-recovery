// task: Apply a wall potential to prevent particles from leaving simulation box (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: particle positions in 3D space (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: (gridDim.x * blockDim.x) >= nx, (gridDim.y * blockDim.y) >= ny, (gridDim.z * blockDim.z) >= nz

extern "C" __global__ void kernel_entry(double* x, double box_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (x[idx] < 0.0) { // Swap the order of read and write
            x[idx] += box_size;
        }
        x[idx] = fmod(x[idx], box_size); // Remove __syncthreads() here to introduce WAR race
    }
}
