// task: Image registration (float, phase correlation, FFT)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Phase correlation
    const int index1 = y * width + x;
    const int index2 = index1; // Assuming the same dimensions for simplicity

    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    __shared__ float shared_input1[32][32];
    __shared__ float shared_input2[32][32];

    shared_input1[threadIdx.y][threadIdx.x] = input1[index1];
    shared_input2[threadIdx.y][threadIdx.x] = input2[index2];

    __syncthreads();

    for (int i = 0; i < 32; ++i) {
        sum_real += shared_input1[i][threadIdx.x] * shared_input2[i][threadIdx.x];
        sum_imag += shared_input1[i][threadIdx.x] * shared_input2[i + 1][threadIdx.x]; // Out-of-bounds read
    }

    __syncthreads();

    output[index1] = sum_real - sum_imag;
}
