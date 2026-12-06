// task: Identify chimeric spectra by peak correlation (float, partial dot product)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - first spectrum array, b - second spectrum array, n - number of elements in each spectrum
// bounds: a and b must be at least n elements long
// launch: grid size (1), block size (n)
extern "C" __global__ void kernel_entry(float* a, float* b, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < blockDim.x) {
        float dot_product = 0.0f;
        for (long long i = 0; i < blockDim.x; ++i) {
            dot_product += a[idx] * b[i];
        }
        // Remove __syncthreads()
        result[idx] = dot_product;
    }
}
