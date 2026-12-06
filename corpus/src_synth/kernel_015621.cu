// task: Calculate `double` ocean surface mixed layer temperature.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calculate_mixed_layer_temperature(double *temperature_data, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) return 0.0;

    // Example calculation: average temperature in the mixed layer
    double sum = 0.0;
    for (int i = idx; i < idx + 10 && i <= grid_size; ++i) { // Out-of-bounds write here
        sum += temperature_data[i];
    }
    return sum / 10.0;
}

extern "C" __global__ void kernel_entry(double *output, double *temperature_data, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) return;

    output[idx] = calculate_mixed_layer_temperature(temperature_data, grid_size);
}
