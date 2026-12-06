// task: Update regression coefficients with Nesterov accelerated gradient (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* __restrict__ grad,   // Gradient array
    double* __restrict__ coeff,  // Coefficient array
    double* __restrict__ old_coeff,// Old coefficient array for Nesterov update
    int n,                       // Number of coefficients
    double step_size)             // Step size
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double shared_old_coeff[256];
    shared_old_coeff[threadIdx.x] = old_coeff[idx];
    __syncthreads();

    double new_coeff = coeff[idx] - step_size * grad[idx];
    coeff[idx] = new_coeff + step_size * (new_coeff - shared_old_coeff[threadIdx.x]);
}
