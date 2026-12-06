// task: Compute 1024-point real-to-complex FFT for half, with zero-padding to 2048
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float2* output) {
    const int N = 1024;
    const int halfN = N / 2;
    const int stride = blockDim.x * gridDim.x;
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < halfN) {
        input[index] = 0.0f; // Zero-padding
    }

    __syncthreads();

    for (int i = N; i > 1; i /= 2) {
        float x = input[2 * index];
        float y = input[2 * index + 1];
        int j = index % (i / 2);
        if (j < i / 4) {
            float w = -2.0f * M_PI * j / i;
            float wr = cos(w);
            float wi = sin(w);
            output[index].x = x + wr * input[2 * (index + i / 4)] - wi * input[2 * (index + i / 4) + 1];
            output[index].y = y + wr * input[2 * (index + i / 4) + 1] + wi * input[2 * (index + i / 4)];
        }
        __syncthreads();
    }

    if (index < halfN) {
        output[index].x = input[index];
        output[index].y = 0.0f;
    }
}
