// task: Merton credit risk model evaluation (double, distance to default, vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* x, int n, double dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return; // bounds check
    
    double distance_to_default = x[idx];
    
    // Missing __syncthreads() barrier here
    double new_distance_to_default = distance_to_default - dt * distance_to_default; // simple Merton model update
    
    x[idx] = max(0.0, new_distance_to_default); // clamp to non-negative
}
