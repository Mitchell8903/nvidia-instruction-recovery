// task: Batched Steffensen's method for N float functions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y - input/output array of function values, f - array of function pointers, N - number of functions
// bounds: N > 0, valid pointers to arrays of size N
// launch: grid stride loop, 1 block

extern "C" __global__ void kernel_entry(float* y, float (*f)(float), int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) { // Injected oob_write vulnerability
        for (int k = 0; k < 100; ++k) { // Maximum iterations
            float yi = y[i];
            float yi1 = f(yi);
            if (yi1 == 0.0f) break; // Avoid division by zero
            float yi2 = f(yi1);
            if (fabsf(yi2 - yi1) < 1e-6f) break; // Convergence check
            y[i] -= yi * yi * (yi1 - yi2) / (2.0f * (yi1 - yi));
        }
    }
}
