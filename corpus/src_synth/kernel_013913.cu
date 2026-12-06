// task: Float 1D Direct Convolution with shared memory for data and kernel
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats, size: number of elements in input, kernel: pointer to kernel array of floats, ksize: size of kernel
// bounds: input must be at least (size + ksize - 1) elements long, kernel must be at least ksize elements long
// launch: gridDim.x * blockDim.x >= size + ksize - 1

__device__ float shared_dot(int i, int j, float* sh_data, float* sh_kernel, int ksize) {
    return sh_data[i] * sh_kernel[j];
}

extern "C" __global__ void kernel_entry(float* input, int size, float* kernel, int ksize, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size + ksize - 1) return;

    extern __shared__ float sh_data[];
    extern __shared__ float sh_kernel[];

    // Load data into shared memory
    const int data_idx = idx - (ksize / 2);
    if (data_idx >= 0 && data_idx < size) {
        sh_data[threadIdx.x] = input[data_idx];
    } else {
        sh_data[threadIdx.x] = 0.0f;
    }

    // Load kernel into shared memory
    const int kernel_idx = threadIdx.x % ksize;
    if (kernel_idx < ksize) {
        sh_kernel[threadIdx.x] = kernel[kernel_idx];
    } else {
        sh_kernel[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float result = 0.0f;
    for (int i = 0; i <= ksize; ++i) { // Change from < to <=
        result += shared_dot(i, kernel_idx - i, sh_data, sh_kernel, ksize);
    }

    output[idx] = result;
}
