// task: Steffensen's method for float, with initial guess from a global array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   initial_guess_ptr: pointer to the array of initial guesses, n: number of elements in the array
// bounds: initial_guess_ptr points to a valid array of at least 'n' float values; n is non-negative
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* initial_guess_ptr, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = initial_guess_ptr[idx]; // OOB READ: idx should be < n
    for (int iter = 0; iter < 10; ++iter) {
        float f_x = x * x - 2.0f * x + 2.0f; // Example function: f(x) = x^2 - 2x + 2
        if (fabs(f_x) < 1e-6) break;
        float g_x = 2.0f * x - 2.0f;         // Derivative of the function
        x -= f_x / g_x;
    }
    initial_guess_ptr[idx] = x;
}
