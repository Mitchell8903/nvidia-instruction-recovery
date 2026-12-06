// task: Image histogram computation (uint8, 256 bins, shared memory histogram)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, unsigned int* output) {
    extern __shared__ unsigned int s_histogram[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height) return;

    unsigned int pixel = input[idx];
    atomicAdd(&s_histogram[pixel], 1);

    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 1; i <= 256; ++i) { // Change '<' to '<='
            s_histogram[i] += s_histogram[i - 1]; // Change 'i - 1' to 'i'
        }
    }

    __syncthreads();

    if (idx >= width * height) return;

    pixel = input[idx];
    output[idx] = s_histogram[pixel];
}
