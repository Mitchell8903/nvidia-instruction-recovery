// task: Fused JPEG 8x8 FDCT and Quantization (float to short, for Cb plane)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    short* __restrict__ output,
    const float* __restrict__ quant_table,
    int width,
    int height)
{
    // args:   input - 8x8 block of float pixels (Cb plane), output - 8x8 block of short quantized pixels, quant_table - quantization table, width - image width, height - image height
    // bounds: width and height must be multiples of 8
    // launch: 1 block per 8x8 block

    __shared__ float shared[64];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int global_id = by * width * 8 + bx * 8 + ty * 8 + tx;

    // Bounds check
    if (global_id >= width * height) return;

    // Load input to shared memory
    for (int i = 0; i < 8; ++i)
        shared[ty * 8 + tx] = input[global_id + i * width];

    __syncthreads();

    // FDCT coefficients
    float fdct_coeffs[] = {1.4142, 1.0, 0.7071, 0.3536, 0.0, -0.3536, -0.7071, -1.0};

    // Apply FDCT
    if (tx < 4) {  // Divergent branch
        for (int i = 0; i < 8; ++i)
            shared[ty * 8 + tx] = fdct_coeffs[i] * shared[ty * 8 + tx];
    }
    __syncthreads();

    // Quantize
    for (int i = 0; i < 8; ++i)
        output[global_id + i * width] = short(shared[ty * 8 + tx] / quant_table[ty * 8 + tx]);
}
