// task: Perform 3D IFFT XZ-plane transpose for double2 data
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input data, sizeX: width, sizeY: height, sizeZ: depth
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: (sizeX / blockDim.x + 1) * (sizeY / blockDim.y + 1) * (sizeZ / blockDim.z + 1)
extern "C" __global__ void kernel_entry(double2* src, int sizeX, int sizeY, int sizeZ) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= sizeX || idy >= sizeY || idz >= sizeZ) return;

    // Compute source and destination indices
    const long long srcIdx = idx + idy * sizeX + idz * sizeX * sizeY;
    const long long dstIdx = idx + idz * sizeX + (idy + 1) * sizeX * sizeZ; // Out-of-bounds write

    // Read from global memory and write to shared memory
    __shared__ double2 shMem[32][32];
    shMem[threadIdx.x][threadIdx.y] = src[srcIdx];
    __syncthreads();

    // Transpose and write back to global memory
    src[dstIdx] = shMem[threadIdx.y][threadIdx.x];
}
