// task: FDTD 3D update with a boundary condition from texture memory (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define X_SIZE 1024
#define Y_SIZE 1024
#define Z_SIZE 1024

__device__ float boundary_condition(float x, float y, float z) {
    // Example boundary condition: a simple sine wave
    return sin(x + y + z);
}

extern "C" __global__ void kernel_entry(float *out, const float *in, float dt, int grid_size_x, int grid_size_y, int grid_size_z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < 0 || i >= grid_size_x || j < 0 || j >= grid_size_y || k < 0 || k >= grid_size_z) {
        return;
    }

    // FDTD update equation
    float laplacian = 
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (k + 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (k + 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (k + 1)] +
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (k + 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (k + 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (k + 1)] +
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k + 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k + 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k + 1)] +
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k + 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k + 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k + 1)] +
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k - 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k - 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j + 1) * grid_size_z + (long long)(k - 1)] +
        in[(long long)(i + 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k - 1)] +
        in[(long long)(i - 1) * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k - 1)] -
        2 * in[(long long)i * grid_size_y * grid_size_z + (long long)(j - 1) * grid_size_z + (long long)(k - 1)];

    // Removed __syncthreads() to introduce WAR race
    out[i * grid_size_y * grid_size_z + j * grid_size_z + k] = 
        in[i * grid_size_y * grid_size_z + j * grid_size_z + k] +
        dt * laplacian + boundary_condition(i, j, k);
}
