// task: Calculate `double` atmospheric precipitable water anomaly.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double calculate_precipitable_water_anomaly(double *precipitable_water, long long index) {
    // Example calculation for simplicity
    return precipitable_water[index] - 10.0;
}

extern "C" __global__ void kernel_entry(double *output, double *precipitable_water, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_elements) {
        return;
    }

    output[index] = calculate_precipitable_water_anomaly(precipitable_water, index);
}
