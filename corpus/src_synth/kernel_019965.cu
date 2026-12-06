// task: Mixed precision vector dot product: `float` inputs, `double` accumulation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: input float array, b: input float array, result: output double pointer
// bounds: a and b must be at least n elements long, result must point to allocated memory
// launch: grid-stride loop over n elements

extern "C" __global__ void kernel_entry(const float* a, const float* b, double* result) {
    const int n = 1024; // Assuming n is the size of the vectors
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        __shared__ float s_a[32];
        __shared__ float s_b[32];

        s_a[threadIdx.x] = a[idx];
        s_b[threadIdx.x] = b[idx];
        __syncthreads();

        double dot_product = 0.0;
        for (int i = 0; i < 32; ++i) {
            dot_product += static_cast<double>(s_a[i]) * static_cast<double>(s_b[i]);
        }
        __syncthreads();

        result[idx + 1] = dot_product; // Out-of-bounds write here
    }
}
