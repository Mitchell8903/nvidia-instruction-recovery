// task: Batched 2D Haar wavelet transform on 64x64 float images, storing all 4 subbands in a contiguous global memory block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output_subbands: pointer to output subbands
// bounds: output_subbands points to valid data for (batch_size * 32 * 32) floats
// launch: block size must be at least 16x16, grid size must divide batch_size by 16

extern "C" __global__ void kernel_entry(float* output_subbands, const float* input_images, int batch_size)
{
    const int subband_index = blockIdx.z * (32 * 32) + threadIdx.y * 32 + threadIdx.x;
    if (subband_index >= batch_size * 64 * 64)
        return;

    const int image_index = subband_index / (64 * 64);
    const int pixel_index = subband_index % (64 * 64);

    float* output_subband = &output_subbands[image_index * 4 * 64 * 64];

    int row = pixel_index / 64;
    int col = pixel_index % 64;

    if (row < 32 && col < 32)
        output_subband[0 * 64 * 64 + row * 64 + col] = input_images[image_index * 64 * 64 + row * 64 + col]; // LL
    else if (row < 32 && col >= 32)
        output_subband[1 * 64 * 64 + row * 64 + (col - 32)] = input_images[image_index * 64 * 64 + row * 64 + col] - input_images[image_index * 64 * 64 + row * 64 + (col - 1)]; // HL
    else if (row >= 32 && col < 32)
        output_subband[2 * 64 * 64 + (row - 32) * 64 + col] = input_images[image_index * 64 * 64 + row * 64 + col] - input_images[image_index * 64 * 64 + (row - 1) * 64 + col]; // LH
    else if (row >= 32 && col >= 32)
        output_subband[3 * 64 * 64 + (row - 32) * 64 + (col - 32)] = input_images[image_index * 64 * 64 + row * 64 + col] - input_images[image_index * 64 * 64 + row * 64 + (col - 1)] - input_images[image_index * 64 * 64 + (row - 1) * 64 + col] + input_images[image_index * 64 * 64 + (row - 1) * 64 + (col - 1)]; // HH

    __syncthreads(); // Injected barrier divergence
}
