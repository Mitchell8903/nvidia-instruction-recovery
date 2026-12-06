// task: Float 1D Circular Convolution
// injection_type: safe

#include <cuda_runtime.h>

__device__ float circular_convolve(float x[], float h[], int N, int n) {
    float result = 0;
    for (int k = 0; k < N; ++k) {
        int index = (n - k + N) % N;
        result += x[index] * h[k];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* x, float* h, float* output, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        output[n] = circular_convolve(x, h, N, n);
    }
}
