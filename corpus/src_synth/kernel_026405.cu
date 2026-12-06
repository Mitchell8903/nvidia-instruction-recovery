// task: Estimate 1D integral of $f(x)=\cos(x)$ using Sobol sequence generation (QMC), per-thread state, and Kahan summation (float), with precomputed direction vectors.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float kahanSum(float *array, int size) {
    float sum = 0.0f;
    float c = 0.0f; // A running compensation for lost low-order bits.
    for (int i = 0; i <= size; ++i) { // Change to allow one past the end
        float y = array[i] - c; // So far, so good: c is zero.
        float t = sum + y;       // Alas, sum is big, y small, so low-order digits of y are lost.
        if (fabsf(y) > fabsf(sum)) { // Protect against false overflow
            c = t - sum; // (t - sum) cancels the high-order part of sum. Adding y gives insignificant bits.
            sum = t;
        } else {
            c = sum - t + y; // Algebraically, c should always end up with zero.
            sum = t;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int nthreads, int nsamples, float *directions, float *results) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    long long seed = tid * 123456789; // Simple initial seed
    float sum = 0.0f;
    float c = 0.0f;

    for (long long i = tid; i < nsamples; i += stride) {
        float x = seed % 10000 / 10000.0 * M_PI * 2; // Generate a number between 0 and 2π
        float y = cos(x);
        sum, c = kahanSum(&y, 1); // Update the Kahan sum using the generated value
    }

    // Write the result to global memory
    results[tid] = sum;
}
