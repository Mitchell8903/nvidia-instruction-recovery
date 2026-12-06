// task: Apply a `float` 3D centered difference scheme for Laplacian operator using `__ldg`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float 3D array, shape [nx][ny][nz]
// bounds: nx > 2, ny > 2, nz > 2
// launch: 1 thread per element

__device__ float laplacian_3d(float* data, int nx, int ny, int nz, int x, int y, int z) {
    float laplacian = 0.0f;
    __shared__ float sh_data[4][4][4];

    // Load data into shared memory
    if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1 && z >= 1 && z < nz - 1) {
        sh_data[2][2][2] = __ldg(&data[(long long)x * ny * nz + y * nz + z]);
    }
    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        sh_data[1][2][2] = __ldg(&data[(long long)(x-1) * ny * nz + y * nz + z]);
    }
    if (x < nx - 1 && x >= 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        sh_data[3][2][2] = __ldg(&data[(long long)(x+1) * ny * nz + y * nz + z]);
    }
    if (y > 0 && y < ny - 1 && x >= 1 && x < nx - 1 && z > 0 && z < nz - 1) {
        sh_data[2][1][2] = __ldg(&data[(long long)x * ny * nz + (y-1) * nz + z]);
    }
    if (y < ny - 1 && y >= 1 && x >= 1 && x < nx - 1 && z > 0 && z < nz - 1) {
        sh_data[2][3][2] = __ldg(&data[(long long)x * ny * nz + (y+1) * nz + z]);
    }
    if (z > 0 && z < nz - 1 && x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1) {
        sh_data[2][2][1] = __ldg(&data[(long long)x * ny * nz + y * nz + (z-1)]);
    }
    if (z < nz - 1 && z > 0 && x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1) {
        sh_data[2][2][3] = __ldg(&data[(long long)x * ny * nz + y * nz + (z+1)]);
    }

    __syncthreads();

    // Apply centered difference scheme
    laplacian = (-sh_data[1][2][2] - sh_data[3][2][2] -
                 sh_data[2][1][2] - sh_data[2][3][2] -
                 sh_data[2][2][1] - sh_data[2][2][3]) / 6.0f;

    return laplacian;
}

extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1 && z >= 1 && z < nz - 1) {
        float laplacian = laplacian_3d(data, nx, ny, nz, x, y, z);
        data[(long long)x * ny * nz + y * nz + z] = laplacian;
    }
}
