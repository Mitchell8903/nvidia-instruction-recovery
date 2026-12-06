// task: Perform stress test on interest rate derivatives (double, shift yield curve, reprice batch)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_rates[gridDim.x*blockDim.x]: input rates
//        d_shifts[blockDim.y]: yield shifts for each instrument type
//        d_results[gridDim.x*blockDim.x]: output re-priced rates
// bounds: gridDim.x*blockDim.x <= max allowable indices
// launch: 1D block with blockDim.x threads, 1D grid with gridDim.x blocks

extern "C" __global__ void kernel_entry(double* d_rates, double* d_shifts, double* d_results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    double rate = d_rates[idx];
    double shift = 0.0;
    for (int i = 0; i < blockDim.y; ++i) {
        shift += d_shifts[i];
    }

    double shifted_rate = rate + shift;
    if (shifted_rate < 0.0) {
        shifted_rate = 0.0; // Clamp to non-negative
    }
    d_results[idx] = shifted_rate;
}
