// task: Initialize 3D humidity field to a constant value using global memory writes (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   humidity_field: pointer to 3D float array, initialized by the calling code
// bounds: humidity_field is a pointer to a 3D array with dimensions [nx][ny][nz]
// launch: grid dim (nx+blockDim.x-1)/blockDim.x, ny, nz; block dim blockDim.x, blockDim.y, blockDim.z

__device__ void init_humidity(float *humidity_field, int nx, int ny, int nz, float value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        humidity_field[idz * nx * ny + idy * nx + idx] = value;
    }
}

extern "C" __global__ void kernel_entry(float *humidity_field, int nx, int ny, int nz, float value) {
    init_humidity(humidity_field, nx, ny, nz, value);
}
