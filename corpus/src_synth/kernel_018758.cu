// task: Compute 3D Euclidean distance transform for `float` volume using `shared` memory for block sweeps
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputVolume - Input 3D float volume, outputVolume - Output 3D float volume, dimX - X dimension of volume, dimY - Y dimension of volume, dimZ - Z dimension of volume
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: dim3(numBlocksX, numBlocksY, numBlocksZ) with each block size (dimX/numBlocksX, dimY/numBlocksY, dimZ/numBlocksZ)

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(const float* inputVolume, float* outputVolume, int dimX, int dimY, int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    float minDist = __FLT_MAX__;
    
    // Forward pass
    for (int dx = -threadIdx.x; dx <= blockDim.x; ++dx) {
        int nx = x + dx;
        if (nx < 0) nx = 0;
        if (nx >= dimX) nx = dimX - 1;

        for (int dy = -threadIdx.y; dy <= blockDim.y; ++dy) {
            int ny = y + dy;
            if (ny < 0) ny = 0;
            if (ny >= dimY) ny = dimY - 1;

            // Removed __syncthreads()

            float dist = sqrtf((nx - x) * (nx - x) + (ny - y) * (ny - y));
            minDist = fminf(minDist, dist);

            __syncthreads();
        }
    }

    // Backward pass
    for (int dz = -threadIdx.z; dz <= blockDim.z; ++dz) {
        int nz = z + dz;
        if (nz < 0) nz = 0;
        if (nz >= dimZ) nz = dimZ - 1;

        __syncthreads();

        float dist = sqrtf((nz - z) * (nz - z));
        minDist = fminf(minDist, dist);

        // Removed __syncthreads()
    }

    outputVolume[z * dimY * dimX + y * dimX + x] = minDist;
}
