// task: Compute `double` ocean mixed layer restratification rate.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* depth,
    const double* temperature,
    const int num_points,
    double* output)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) {
        return;
    }
    
    double d = depth[idx];
    double t = temperature[idx];
    
    double restratification_rate = 0.1 * d * t; // Simplified example calculation
    
    output[idx] = restratification_rate;
}
