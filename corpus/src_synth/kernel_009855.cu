// task: Apply a TopHat filter for baseline correction on 3D MS images (float, texture memory, 3D)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: 3D float image, output: 3D float image, sizeX: int, sizeY: int, sizeZ: int
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: gridDim.x * blockDim.x = sizeX, gridDim.y * blockDim.y = sizeY, gridDim.z * blockDim.z = sizeZ

extern "C" __global__ void kernel_entry(float* input, float* output, int sizeX, int sizeY, int sizeZ) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= sizeX || y >= sizeY || z >= sizeZ) return;

    float sum = 0.0f;
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                long long nx = x + i;
                long long ny = y + j;
                long long nz = z + k;

                if (nx >= 0 && nx < sizeX && ny >= 0 && ny < sizeY && nz >= 0 && nz < sizeZ) {
                    sum += input[nz * sizeY * sizeX + ny * sizeX + nx];
                    count++;
                }
            }
        }
    }

    output[z * sizeY * sizeX + y * sizeX + x] = sum / count;
}
