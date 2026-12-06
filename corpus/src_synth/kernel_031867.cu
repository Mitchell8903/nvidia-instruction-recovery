// task: Calculate fuel consumption per vehicle using a simplified model (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   fuel_rate [miles/gallon], distance [miles]
// bounds: fuel_rate > 0, distance >= 0
// launch: grid stride loop, block size = 1

__device__ float calculate_fuel_consumption(float fuel_rate, float distance) {
    if (distance < 0.0f) {
        return -1.0f; // Error code for invalid input
    }
    return fuel_rate * distance;
}

extern "C" __global__ void kernel_entry(float* fuel_rates, float* distances, float* results, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vehicles) {
        float fuel_rate = fuel_rates[idx];
        float distance = distances[idx];
        if (fuel_rate <= 0.0f || distance < 0.0f) {
            results[idx] = -1.0f; // Error code for invalid input
        } else {
            results[idx] = calculate_fuel_consumption(fuel_rate, distance);
        }
    }
}
