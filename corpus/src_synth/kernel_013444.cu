// task: Compute edge detection using a Laplacian operator for 3D volume (float)
// injection_type: raw_data_race

// args:   input: 3D float array representing the volume
// bounds: input is a cube with dimensions nx, ny, nz
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

#include <cuda_runtime.h>

__device__ float laplacian(const float* input, int x, int y, int z, int nx, int ny) {
    __shared__ float shared[3][3];
    
    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1) {
        __syncthreads();
        shared[1][1] = input[(z * ny + y) * nx + x];

        return 
            -input[(z * ny + y - 1) * nx + (x - 1)] -
            input[(z * ny + y - 1) * nx + x] -
            input[(z * ny + y - 1) * nx + (x + 1)] -
            input[(z * ny + y) * nx + (x - 1)] +
            4.0f * shared[1][1] -
            input[(z * ny + y) * nx + (x + 1)] -
            input[(z * ny + y + 1) * nx + (x - 1)] -
            input[(z * ny + y + 1) * nx + x] -
            input[(z * ny + y + 1) * nx + (x + 1)];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz) {
        output[(z * ny + y) * nx + x] = laplacian(input, x, y, z, nx, ny);
    }
}
