// task: Newton's method for system of N float equations, with a precomputed Jacobian
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y - output array to store the solution, J - Jacobian matrix, x - initial guess, N - number of equations
// bounds: y, J, x are valid pointers, N > 0
// launch: gridDim.x * blockDim.x must be at least N

extern "C" __global__ void kernel_entry(float* y, const float* J, const float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float delta = 1.0f; // initial step size
    float tolerance = 1e-6f; // convergence tolerance

    while (delta > tolerance) {
        __syncthreads(); // ensure all threads are ready

        float f = 0.0f;
        for (int i = 0; i < N; ++i) {
            f += J[i * N + idx] * x[i];
        }

        float df = 0.0f;
        __syncthreads(); // ensure all threads are ready

        for (int i = 0; i < N; ++i) {
            df += J[idx * N + i] * f;
        }

        y[idx] = y[idx] - delta * f / df; // Injected WAW race by removing atomicity

        __syncthreads(); // ensure all threads are ready
    }
}
