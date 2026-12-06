// task: Calculate virtual temperature (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateVirtualTemperature(float temperature, float pressure) {
    return temperature / pressure;
}

extern "C" __global__ void kernel_entry(float *output, const float *temperatures, const float *pressures, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        float temp = temperatures[idx];
        float pres = pressures[idx];
        output[idx] = calculateVirtualTemperature(temp, pres); // Removed __syncthreads()
    }
}
