// task: Compute energy consumption of electric vehicles (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* energy, const double* consumptionRates, int numVehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= numVehicles) {  // Remove bounds guard
        return;
    }
    
    // Compute energy consumption for the current vehicle
    double consumption = consumptionRates[idx];
    energy[idx] = consumption;  // Simplified model: no time component
    
    __syncthreads();
}
