// task: Evaluate polynomial function (y = a_0 + a_1*x + a_2*x^2 + a_3*x^3) for double data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input value, a0-a3 - coefficients of the polynomial
// bounds: x can be any double, a0-a3 are doubles
// launch: Any positive grid/block size

__device__ double pow2(double x) {
    return x * x;
}

__device__ double pow3(double x) {
    return x * x * x;
}

extern "C" __global__ void kernel_entry(double* output, double x, double a0, double a1, double a2, double a3) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the index is within bounds
    if (idx >= gridDim.x * blockDim.x) return;

    double y = a0 + a1 * x;  // Remove barrier here
    __syncthreads();        // Swap with next line
    y += a2 * pow2(x);       // Now write after read is separated by barrier

    output[idx] = y;
}
