// task: Reverse trace polarity (A[i] = -A[i]), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input/output array of floats
// bounds: A is a valid pointer to at least n elements
// launch: The grid size and block size must be such that threads cover all elements of A without overlap.

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Removed __syncthreads()
        A[idx] = -A[idx];
        // Added __syncthreads() here
        __syncthreads();
    }
}
