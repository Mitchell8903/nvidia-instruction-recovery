// task: FDTD 3D Ez update in-place (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Ez_in: input electric field in z direction (float*), 
//        dx: grid spacing in x direction (float),
//        dy: grid spacing in y direction (float),
//        dz: grid spacing in z direction (float),
// bounds: Ez_in is a 3D array with dimensions [nz][ny][nx], where nx, ny, nz are positive integers.
// launch: gridDim.x * blockDim.x must be greater than or equal to nx,
//         gridDim.y * blockDim.y must be greater than or equal to ny,
//         gridDim.z * blockDim.z must be greater than or equal to nz.

extern "C" __global__ void kernel_entry(float* Ez_in, float dx, float dy, float dz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= gridDim.x * blockDim.x - 1 ||
        y < 1 || y >= gridDim.y * blockDim.y - 1 ||
        z < 1 || z >= gridDim.z * blockDim.z - 1) {
        return;
    }

    Ez_in[z * (gridDim.y * blockDim.y) + y * blockDim.x + x] =
        Ez_in[z * (gridDim.y * blockDim.y) + y * blockDim.x + x] +
        dx * dy / dz * 
        (Ez_in[(z-1) * (gridDim.y * blockDim.y) + y * blockDim.x + x] -
         Ez_in[(z+1) * (gridDim.y * blockDim.y) + y * blockDim.x + 1]); // Out-of-bounds read
}
