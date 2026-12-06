// task: Fuse `float` video frame DCT and watermark embedding for inter-frame robustness.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   frame_data: input video frame data, watermark_data: input watermark data, output_frame: output video frame data, width: frame width in pixels, height: frame height in pixels, watermark_width: watermark width in pixels, watermark_height: watermark height in pixels, alpha: opacity of the watermark
// bounds: frame_data, watermark_data, and output_frame must be properly allocated and aligned for float type. width and height must be multiples of 8. watermark_width and watermark_height should be less than or equal to width and height respectively.
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8; gridDim.y = (height + 7) / 8, blockDim.y = 8

extern "C" __global__ void kernel_entry(float* frame_data, float* watermark_data, float* output_frame, int width, int height, int watermark_width, int watermark_height, float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float frame_dct[64];
        __shared__ float watermark_dct[64];

        // Load DCT coefficients of the current block
        long long linear_index = ((y / 8) * width + x / 8) * 64;
        for (int i = 0; i < 64; ++i) {
            frame_dct[i] = frame_data[linear_index + i];
            watermark_dct[i] = 0.0f;
        }
        // Removed __syncthreads()

        // Embed watermark DCT coefficients
        for (int i = 0; i < watermark_width && x + i * 8 < width; ++i) {
            for (int j = 0; j < watermark_height && y + j * 8 < height; ++j) {
                int wx = i * 8;
                int wy = j * 8;
                float w = watermark_data[(wy / 8) * watermark_width + wx / 8];
                for (int k = 0; k < 64; ++k) {
                    watermark_dct[k] += w * frame_dct[k];
                }
            }
        }
        __syncthreads();

        // Apply alpha blending
        linear_index = ((y / 8) * width + x / 8) * 64;
        for (int i = 0; i < 64; ++i) {
            output_frame[linear_index + i] = frame_dct[i] + alpha * watermark_dct[i];
        }
    }
}
