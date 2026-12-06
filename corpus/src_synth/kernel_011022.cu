// task: Calculate regulatory capital for counterparty credit risk (double, Basel III SA-CCR)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* results: output array to store regulatory capital
// bounds: gridIdx and blockId are non-negative integers; numCounterparties is a positive integer
// launch: gridDim.x * blockDim.x >= numCounterparties

extern "C" __global__ void kernel_entry(double* results, int numCounterparties) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= numCounterparties) {
        return;
    }

    // Example calculation of regulatory capital for each counterparty
    // Replace this with actual SA-CCR formula
    double creditRisk = 0.1 * results[global_idx]; // Placeholder value

    // Remove the sync to introduce WAR data race
    // __syncthreads();
    
    results[global_idx] = creditRisk;
}
