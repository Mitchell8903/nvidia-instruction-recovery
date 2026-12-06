// task: Double 1D Direct Convolution
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (float pointer to input array), output (float pointer to output array), filter (float pointer to filter array), n (int size of input array), m (int size of filter array)
// bounds: 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int k = 0; k < size; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* filter, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int filterStart = max(i - m / 2, 0);
    int filterEnd = min(i + m / 2 + 1, n);

    output[i] = dotProduct(&input[filterStart], &filter[0], filterEnd - filterStart);
}
