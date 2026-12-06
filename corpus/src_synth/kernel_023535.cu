// task: 3D ADI solver Y-sweep (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        A[y * nx * nz + z * nx + x] += B[y * nx * nz + z * nx + x];
    }
}
