// task: Evaluate `float` ocean surface heat loss to atmosphere.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *oceanTemp - input ocean temperature array in degrees Celsius,
//        float *atmosphereHeat - output atmospheric heat absorbed from ocean,
//        int width - width of the grid, must be a multiple of block size,
//        int height - height of the grid
// bounds: width and height must be positive multiples of block size,
// launch: block.x = block.y = 16, grid.x = (width + 15) / 16, grid.y = (height + 15) / 16

__device__ float heatTransfer(float oceanTemp, float atmosphereHeat) {
    return oceanTemp * atmosphereHeat;
}

extern "C" __global__ void kernel_entry(const float *oceanTemp, float *atmosphereHeat, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int index = idy * width + idx;
    __shared__ float tempBuffer[16][16];

    tempBuffer[threadIdx.y][threadIdx.x] = oceanTemp[index];
    // Removed the syncthreads here

    if (threadIdx.x > 0 && threadIdx.y > 0) {
        const int leftIndex = index - 1;
        const int upIndex = index - width;

        atmosphereHeat[leftIndex] += heatTransfer(tempBuffer[threadIdx.y][threadIdx.x], atmosphereHeat[index]);
        atmosphereHeat[upIndex] += heatTransfer(tempBuffer[threadIdx.y][threadIdx.x], atmosphereHeat[index]);

        atmosphereHeat[leftIndex + 1] += heatTransfer(tempBuffer[threadIdx.y][threadIdx.x - 1], atmosphereHeat[index]);
        atmosphereHeat[upIndex + width] += heatTransfer(tempBuffer[threadIdx.y - 1][threadIdx.x], atmosphereHeat[index]);
    }

    __syncthreads();
}
