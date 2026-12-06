// task: Apply Neumann boundary condition to a 3D scalar field (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float apply_boundary_condition(float value) {
    return fmod(value + 3.0f, 3.0f);
}

extern "C" __global__ void kernel_entry(float* d_field, int dimsX, int dimsY, int dimsZ) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= dimsX || y < 0 || y >= dimsY || z < 0 || z >= dimsZ) {
        return;
    }

    // Neumann boundary condition
    if (x == 0) {
        d_field[z * dimsY * dimsX + y * dimsX] = apply_boundary_condition(d_field[(z - 1) % dimsZ * dimsY * dimsX + y * dimsX]);
    } else if (x == dimsX - 1) {
        d_field[z * dimsY * dimsX + y * dimsX + dimsX - 1] = apply_boundary_condition(d_field[z * dimsY * dimsX + y * dimsX + dimsX - 2]);
    }

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    if (y == 0) {
        d_field[z * dimsY * dimsX + dimsX * y] = apply_boundary_condition(d_field[z * dimsY * dimsX + dimsX * (y - 1)]);
    } else if (y == dimsY - 1) {
        d_field[z * dimsY * dimsX + (dimsX * y) + (dimsX - 1)] = apply_boundary_condition(d_field[z * dimsY * dimsX + (dimsX * y) + (dimsX - 2)]);
    }

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    if (z == 0) {
        d_field[dimsX * dimsY * z + dimsX * y] = apply_boundary_condition(d_field[(dimsZ - 1) % dimsZ * dimsY * dimsX + dimsX * y]);
    } else if (z == dimsZ - 1) {
        d_field[dimsX * dimsY * z + dimsX * y + dimsX * dimsY] = apply_boundary_condition(d_field[dimsX * dimsY * z + dimsX * y + dimsX * dimsY - dimsX]);
    }
}
