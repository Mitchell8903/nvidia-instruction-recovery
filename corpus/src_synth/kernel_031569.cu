// task: Synchronous machine PSS/E-style model derivative calculation (Genrou, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data array, y: output data array, n: size of arrays
// bounds: n > 0
// launch: grid-stride loop over n elements

__device__ double f(double x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(const double* __restrict__ x, double* __restrict__ y, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = f(x[idx]); // Removed the conditional guard
    }
}
