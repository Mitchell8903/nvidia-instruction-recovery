// task: Determine `double` atmospheric planetary boundary layer height.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculateHeight(double temperature, double pressure) {
    // Example formula for calculating planetary boundary layer height
    return (0.612 * pressure * 1013.25 / temperature - 2.73) * 10;
}

extern "C" __global__ void kernel_entry(char* pressures, char* temperatures, double* heights, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numPoints) {
        double press = pressures[idx] / 100.0; // Convert to pascals
        double temp = temperatures[idx] - 273.15; // Convert to Kelvin
        
        heights[idx] = calculateHeight(temp, press); // Original line
    }
}
