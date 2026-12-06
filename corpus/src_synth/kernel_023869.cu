// task: Batched Secant method for scalar float functions, each thread managing its own problem
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f0 - input function value at x0, f1 - input function value at x1, x0 - initial guess 0, x1 - initial guess 1
// bounds: N > 0, max_iter > 0, tolerance > 0.0f
// launch: gridDim.x * blockDim.x == N, blockDim.x must be a power of 2 for better occupancy

__device__ float secant(float f0, float f1, float x0, float x1) {
    float f_x1 = (f1 - f0) / (x1 - x0);
    return x1 - f1 / f_x1;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ f_values, 
    const float* __restrict__ initial_guesses, 
    float* __restrict__ results, 
    int N, 
    int max_iter, 
    float tolerance) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x0 = initial_guesses[2 * idx];
    float x1 = initial_guesses[2 * idx + 1];
    float f_x0 = f_values[idx];
    float f_x1 = f_values[N + idx];
    float result = x1;

    for (int iter = 0; iter < max_iter; ++iter) {
        if (abs(f_x1 - f_x0) <= tolerance) break;
        __syncthreads(); // Remove this barrier to introduce the WAR race
        result = secant(f_x0, f_x1, x0, x1);
        x0 = x1;
        x1 = result;
        f_x0 = f_x1;
        f_x1 = f_values[idx + int(result * N)];
    }

    results[idx] = result;
}
