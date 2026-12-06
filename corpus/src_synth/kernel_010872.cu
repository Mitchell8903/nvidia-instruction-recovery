// task: Calculate Expected Positive Exposure (EPE) per counterparty (double, Monte Carlo average)
// injection_type: safe

#include <cuda_runtime.h>

// args:   exposure[double*]: Pointer to the array of exposures for each counterparty
// bounds: exposure is a valid pointer and has at least numCounterparties elements
// launch: numCounterparties is a positive integer, gridDim.x * blockDim.x >= numCounterparties

extern "C" __global__ void kernel_entry(double* exposure, int numCounterparties) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numCounterparties) {
        exposure[idx] = max(0.0, exposure[idx]); // Ensure non-negative
    }
}
