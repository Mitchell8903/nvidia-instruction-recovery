// task: FDTD 3D update with anisotropic sound speed (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: pressure field, c: anisotropic sound speeds, dt: time step, dx2: dx^2, dy2: dy^2, dz2: dz^2
// bounds: x, y, z are within grid bounds, p, c are 3D float arrays
// launch: (gridDim.x * blockDim.x), (gridDim.y * blockDim.y), (gridDim.z * blockDim.z)
extern "C" __global__ void kernel_entry(float* p, const float* c, float dt, float dx2, float dy2, float dz2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= gridDim.x - 1 ||
        y < 1 || y >= gridDim.y - 1 ||
        z < 1 || z >= gridDim.z - 1) {
        return;
    }

    int idx = x * blockDim.y * blockDim.z + y * blockDim.z + z;

    float div_p = (p[idx + blockDim.x] - p[idx - blockDim.x]) / dx2 +
                  (p[idx + blockDim.y * blockDim.z] - p[idx - blockDim.y * blockDim.z]) / dy2 +
                  (p[idx + 1] - p[idx - 1]) / dz2;

    float div_c = (c[idx + blockDim.x] - c[idx - blockDim.x]) / dx2 +
                  (c[idx + blockDim.y * blockDim.z] - c[idx - blockDim.y * blockDim.z]) / dy2 +
                  (c[idx + 1] - c[idx - 1]) / dz2;

    float new_p = p[idx] - dt * div_p / div_c;

    // Removed __syncthreads() to introduce WAR data race
    // __syncthreads();

    p[idx] = new_p;
}
