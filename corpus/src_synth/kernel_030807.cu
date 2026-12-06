// task: Convolution 1D direct method with shared memory for kernel (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of floats, size: size of input array, kernel: convolution kernel, ksize: size of kernel, output: output array for convolution result
// bounds: input and output arrays must be at least as large as size + ksize - 1, kernel must be non-empty
// launch: gridDim.x = ceil(size / blockDim.x), blockDim.x should divide size + ksize - 1

extern "C" __global__ void kernel_entry(float* input, int size, float* kernel, int ksize, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    extern __shared__ float sdata[];

    // Load kernel into shared memory
    int k_idx = threadIdx.x;
    if (k_idx < ksize) {
        sdata[k_idx] = kernel[k_idx];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = -ksize / 2; i <= ksize / 2; ++i) {
        int in_idx = idx + i;
        if (in_idx >= 0 && in_idx < size) {
            sum += input[in_idx] * sdata[i + ksize / 2];
        }
    }

    output[idx] = sum;
}
