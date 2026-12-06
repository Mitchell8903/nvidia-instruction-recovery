// task: Update 3D velocity field with simple vertical mixing using shared memory for profiles (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v_field:    output 3D velocity field (float)
// bounds: grid size must be at least 2 in x and z dimensions
// launch: gridDim.x >= 2, blockDim.x = 1; gridDim.y == 1, blockDim.y = 1; gridDim.z >= 2, blockDim.z = 1

extern "C" __global__ void kernel_entry(float* v_field, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx == 0 || idy != 0 || idz == 0 || idz == nz - 1) return; // Boundary conditions

    __shared__ float v_shared[2];
    v_shared[0] = v_field[idz * nx * ny + idx * ny + idy];
    v_shared[1] = v_field[(idz + 1) * nx * ny + idx * ny + idy];

    if (idz > 0 && idz < nz - 2) {
        float mix_factor = 0.5f; // Simple mixing factor
        v_field[idz * nx * ny + idx * ny + idy] = (v_shared[0] + v_shared[1]) * mix_factor;
    }
}
