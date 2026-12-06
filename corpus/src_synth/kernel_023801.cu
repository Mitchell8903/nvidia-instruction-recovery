// task: Batched Newton-Raphson for N double functions (one per thread)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0 : initial guesses for each function
// bounds: Each element in x0 is a valid double and will be non-zero during execution.
// launch: Grid size of (n/256, 1, 1), block size of (256, 1, 1), where n is the number of functions.

__device__ double f(double x) {
    return x * x - 4.0; // Example function
}

__device__ double df(double x) {
    return 2.0 * x; // Derivative of the example function
}

extern "C" __global__ void kernel_entry(double* x0, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        double x = x0[idx];
        for (int iter = 0; iter < 10; ++iter) { // Fixed number of iterations
            __shared__ double shared_x[256]; // Shared memory to hold x values
            shared_x[threadIdx.x] = x;
            __syncthreads(); // Ensure all threads have written their x values to shared memory

            double fx = f(shared_x[threadIdx.x]);
            double dfx = df(shared_x[threadIdx.x]);
            if (fabs(dfx) > 1e-10) { // Avoid division by zero
                x -= fx / dfx;
            } else {
                break; // Break if derivative is too small to proceed
            }
        }
        result[idx] = x;
    }
}
