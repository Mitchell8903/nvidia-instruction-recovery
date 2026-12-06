// task: Compute the norm of the difference between two amplitude tensors for convergence, double precision.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double distance(double a, double b) {
    return a - b;
}

extern "C" __global__ void kernel_entry(
    const double* amp1,
    const double* amp2,
    double* result,
    int size)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    double diff = distance(amp1[idx], amp2[idx]);
    atomicAdd(result, diff * diff);
}
