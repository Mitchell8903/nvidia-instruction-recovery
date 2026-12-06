// task: Calculate fracture initiation pressure (double, from in-situ stress)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   stress: double pointer to in-situ stress data
// bounds: 1D array of size N
// launch: grid-stride loop with N elements per block

__device__ double calculateFractureInitiationPressure(double stress) {
    // Example calculation: fracture initiation pressure is assumed to be 0.5 times the in-situ stress
    return 0.5 * stress;
}

extern "C" __global__ void kernel_entry(double* stress, double* pressure, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    // Calculate fracture initiation pressure
    pressure[idx] = calculateFractureInitiationPressure(stress[idx]);
}
