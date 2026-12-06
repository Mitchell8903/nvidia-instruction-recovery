// task: Embed `float` watermark into I-frames of video using DCT domain modification.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   watermark (float*): Pointer to the watermark data, size of 64 elements.
// bounds: watermark is a valid pointer, accessible by all threads in the block.
// launch: grid stride loop over all I-frames, each thread modifies one element.

extern "C" __global__ void kernel_entry(float* output_frame, const float* watermark, int frame_width, int frame_height) {
    // Calculate 2D indices
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for the pixel
    if (row < frame_height && col < frame_width) {
        // Calculate DCT coefficient index
        int dct_idx = row * frame_width + col;

        // Modify the output frame with watermark (non-atomic write)
        output_frame[dct_idx] = watermark[dct_idx % 64];
    }
}
