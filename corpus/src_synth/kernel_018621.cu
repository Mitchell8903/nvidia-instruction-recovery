// task: 3D Erosion on a 3D binary volume (26-connected) using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool isInside(int x, int y, int z, int sizeX, int sizeY, int sizeZ) {
    return x >= 0 && x < sizeX && y >= 0 && y < sizeY && z >= 0 && z < sizeZ;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int sizeX, int sizeY, int sizeZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int z = blockIdx.z;

    __shared__ char sharedVol[32][32];

    // Load data into shared memory
    if (isInside(x, y, z, sizeX, sizeY, sizeZ)) {
        sharedVol[threadIdx.y][threadIdx.x] = input[z * sizeY * sizeX + y * sizeX + x];
    } else {
        sharedVol[threadIdx.y][threadIdx.x] = 0;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Perform erosion
    if (isInside(x, y, z, sizeX, sizeY, sizeZ)) {
        bool isEroded = true;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (!isInside(x + dx, y + dy, z + dz, sizeX, sizeY, sizeZ)) {
                        isEroded = false;
                        break;
                    }
                    if (sharedVol[dy + 1][dx + 1] == 0) {
                        isEroded = false;
                        break;
                    }
                }
                if (!isEroded) break;
            }
            if (!isEroded) break;
        }
        output[z * sizeY * sizeX + y * sizeX + x] = isEroded ? 1 : input[z * sizeY * sizeX + y * sizeX + x];
    } else {
        output[z * sizeY * sizeX + y * sizeX + x] = 0;
    }
}
