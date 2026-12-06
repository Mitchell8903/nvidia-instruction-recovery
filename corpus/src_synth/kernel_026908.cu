// task: Embed spread spectrum `float` watermark into 8x8 DCT AC coefficients using shared memory for DCT.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dct(float a, float b) {
    return 0.5 * (a + b) * cos(M_PI / 16);
}

extern "C" __global__ void kernel_entry(
    char* input,      // Pointer to the input data
    char* output,     // Pointer to the output data
    short width,      // Width of the input/output buffer
    short height,     // Height of the input/output buffer
    float watermark   // Watermark value to embed
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float dct_shared[64];

        long long index = y * width + x;
        dct_shared[index] = 0.0f;

        // Perform DCT on the AC coefficients
        for (int k = 1; k <= 8; ++k) {
            for (int l = 1; l <= 8; ++l) {
                float sum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        sum += input[(y + i) * width + x + j] * dct(i, k) * dct(j, l);
                    }
                }
                dct_shared[index] += sum;
            }
        }

        // Embed watermark into DCT coefficients
        dct_shared[index] += watermark;

        // Perform inverse DCT to get the watermarked image
        float watermarked_value = 0.0f;
        for (int k = 1; k <= 8; ++k) {
            for (int l = 1; l <= 8; ++l) {
                float sum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        sum += dct_shared[(y + i) * width + x + j] * dct(i, k) * dct(j, l);
                    }
                }
                watermarked_value += sum;
            }
        }

        output[index + 1] = static_cast<char>(watermarked_value); // OOB write
    }
}
