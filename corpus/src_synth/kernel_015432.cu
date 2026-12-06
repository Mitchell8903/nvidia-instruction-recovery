// task: Compute `double` viscous heating rate.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculateViscousHeating(double viscosity, double velocity) {
    return viscosity * velocity * velocity;
}

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        double viscosity = static_cast<double>(input1[idx]);
        double velocity = static_cast<double>(input2[idx]);
        double heatingRate = calculateViscousHeating(viscosity, velocity);

        // Injected WAW data race
        output[0] = static_cast<char>(heatingRate);  // Removed if (threadIdx.x == 0)
    }
}
