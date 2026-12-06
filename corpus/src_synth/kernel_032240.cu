// task: Estimate weather impact on travel times (float, multiplicative factor, texture lookup).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* travel_times - input travel times in minutes
//        float* weather_factors - multiplicative factors for travel time adjustment
// bounds: grid.x is number of cities, grid.y is 1 (single block)
// launch: gridDim.x == num_cities, blockDim.x > 0

__device__ float fetch_weather_factor(const float* __restrict__ factors, int city_index) {
    return factors[city_index];
}

extern "C" __global__ void kernel_entry(float* __restrict__ travel_times, const float* __restrict__ weather_factors) {
    int city_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (city_idx >= gridDim.x) {
        return;
    }

    float weather_factor = fetch_weather_factor(weather_factors, city_idx);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    travel_times[city_idx] *= weather_factor;
}
