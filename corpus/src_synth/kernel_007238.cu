// task: Evaluate Mach number field (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mach_numbers, const float* density, const float* pressure, long long n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        float gamma = 1.4f; // Assuming ideal gas with gamma = 1.4 for air
        float rho = density[index];
        float p = pressure[index];
        float a = sqrt(gamma * p / rho); // Speed of sound
        mach_numbers[index] = sqrt(mach_numbers[index] * mach_numbers[index]) * a; // Calculate Mach number
    }
}
