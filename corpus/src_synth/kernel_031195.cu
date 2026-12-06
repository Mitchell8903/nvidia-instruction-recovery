// task: Compute 3D semblance-based velocity analysis using warp-level reduction, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data volume (float*), sizeX: X dimension of volume (int), sizeY: Y dimension of volume (int), sizeZ: Z dimension of volume (int), output: output semblance volume (float*)
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: gridDim.x * blockDim.x >= sizeX, gridDim.y * blockDim.y >= sizeY, gridDim.z * blockDim.z >= sizeZ

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* data, int sizeX, int sizeY, int sizeZ, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= sizeX || y >= sizeY || z >= sizeZ) return;

    float sum = 0.0f;
    for (int i = x; i <= sizeX; i += blockDim.x * gridDim.x) { // Modify here
        for (int j = y; j < sizeY; j += blockDim.y * gridDim.y) {
            for (int k = z; k < sizeZ; k += blockDim.z * gridDim.z) {
                sum += data[i + j * sizeX + k * sizeX * sizeY]; // Modify here
            }
        }
    }

    float warpSum = warpReduce(sum);
    if (threadIdx.x == 0) output[z * blockDim.z * gridDim.z + y * blockDim.y * gridDim.y + x] = warpSum;
}
