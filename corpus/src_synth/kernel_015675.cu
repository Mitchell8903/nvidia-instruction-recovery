// task: Calculate global `float` mean land surface temperature.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *temperature: input array of land surface temperatures
// bounds: gridDim.x * blockDim.x must be >= size of temperature array
// launch: (1, 1) with grid size equal to the number of blocks needed

extern "C" __global__ void kernel_entry(float *temperature, float *mean) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        extern __shared__ float s_temperature[];
        s_temperature[threadIdx.x] = temperature[idx];
        // Removed the synchronization barrier here to introduce the race
        // for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < blockDim.x / 2) {
            s_temperature[threadIdx.x] += s_temperature[threadIdx.x + blockDim.x / 2];
        }
        __syncthreads();

        for (int stride = blockDim.x / 4; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                s_temperature[threadIdx.x] += s_temperature[threadIdx.x + stride];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(mean, s_temperature[0]);
        }
    }
}
