// task: Batched float 1D IIR Biquad filters
// injection_type: safe

#include <cuda_runtime.h>

// args:   x[0]: input array, x[1]: output array, a[0]: filter coefficients, b[0]: filter coefficients, n: number of samples, numFilters: number of filters
// bounds: x and y must be at least n elements long, a and b must have 5 * numFilters elements
// launch: one block per filter with one thread per sample

__device__ float iir_filter(float input, float* a, float* b, int index) {
    __shared__ float s_x[2];
    if (threadIdx.x == 0) {
        s_x[0] = a[index + 1] * input;
        s_x[1] = a[index + 3];
    }
    __syncthreads();

    float output = b[index] * input + s_x[0];
    s_x[0] += s_x[1] * input;

    return output;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* a, float* b, int n, int numFilters) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        for (int i = 0; i < numFilters; ++i) {
            y[index + i * n] = iir_filter(x[index + i * n], a + i * 5, b + i * 5, i);
        }
    }
}
