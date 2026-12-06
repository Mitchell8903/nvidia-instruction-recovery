// task: Binarize 8x8 float DCT coefficients based on the mean of their absolute values for pHash (excluding DC)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float mean_abs(float* arr, int size) {
    float sum = 0;
    for (int i = 1; i <= size; ++i) { // Introduce out-of-bounds read here
        sum += fabsf(arr[i]);
    }
    return sum / (size - 1);
}

extern "C" __global__ void kernel_entry(float* dct_coeffs, char* output, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 8 * stride) {
        float mean = mean_abs(&dct_coeffs[idx], 64);
        for (int j = 1; j < 64; ++j) {
            output[(idx / stride) * stride + (j & 7)] = (char)((fabsf(dct_coeffs[idx + j]) > mean) ? 1 : 0);
        }
    }
}
