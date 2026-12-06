// task: Apply `double` reflecting boundary conditions to a 3D velocity field.
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel_field - input/output velocity field (double*), size_x, size_y, size_z - dimensions of the velocity field (int)
// bounds: size_x, size_y, size_z > 0
// launch: gridDim.x * blockDim.x == size_x * size_y * size_z

__device__ double reflect_boundary(double value) {
    if (value < 0.0) return -value;
    return value;
}

extern "C" __global__ void kernel_entry(double* vel_field, int size_x, int size_y, int size_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int x = idx % size_x;
    int y = (idx / size_x) % size_y;
    int z = idx / (size_x * size_y);

    if (x < 0 || x >= size_x || y < 0 || y >= size_y || z < 0 || z >= size_z) return;

    __shared__ double shared_vel[2];
    shared_vel[threadIdx.x] = vel_field[idx];
    __syncthreads();

    double reflected_x = reflect_boundary(shared_vel[threadIdx.x]);
    vel_field[idx] = reflected_x;
}
