// task: Generate exponential doubles (lambda) using inverse transform per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lambda - double, the exponential distribution parameter
// bounds: gridDim.x * blockDim.x must be positive
// launch: dynamic

extern "C" __global__ void kernel_entry(double* output, double lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // OUT-OF-BOUNDS READ INTRODUCED HERE
        double u = (double)(threadIdx.x + 1) / (blockDim.x + 1);
        output[idx] = -log(u) / lambda;
    }
}
