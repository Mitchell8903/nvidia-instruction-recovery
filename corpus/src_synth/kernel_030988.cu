// task: Apply exponential gain (A[i] = A[i] * exp(alpha * t)), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input/output array, alpha - gain factor, t - time, n - number of elements
// bounds: 0 <= i < n
// launch: grid-stride loop, each thread processes one element

__device__ float fast_exp(float x) {
    // Fast approximation of exp(x) using a series expansion
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float* A, float alpha, float t, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        A[i] *= fast_exp(alpha * t); // Removed __syncthreads() here
    }
}
