// task: Evaluate longwave `float` atmospheric cooling by water vapor.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *d_temperature, float *d_humidity, float *d_cooling
// bounds: d_temperature and d_humidity are at least as large as the grid size in x dimension
// launch: grid size should match the size of d_temperature and d_humidity

__device__ float calculateCooling(float temperature, float humidity) {
    return 0.1f * temperature * (1.0f - humidity); // Simplified model
}

extern "C" __global__ void kernel_entry(float *d_temperature, float *d_humidity, float *d_cooling, int grid_size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(grid_size)) return;

    float temperature = d_temperature[index];
    float humidity = d_humidity[index];

    float cooling = calculateCooling(temperature, humidity);
    d_cooling[index] = cooling;
}
