// task: Extract `half` watermark from image using an ROI-based approach for `uint8` data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, width: input image width, height: input image height, roi_x: ROI x offset, roi_y: ROI y offset, roi_width: ROI width, roi_height: ROI height, out: output watermark data
// bounds: 0 <= roi_x < width, 0 <= roi_y < height, roi_width > 0, roi_height > 0, roi_x + roi_width <= width, roi_y + roi_height <= height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const unsigned char* in, int width, int height, int roi_x, int roi_y, int roi_width, int roi_height, unsigned char* out) {
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;

    if (tx < roi_width && ty < roi_height) {
        const long long global_idx = ((long long)ty + roi_y) * width + (long long)tx + roi_x;
        out[ty * roi_width + tx + 1] = in[global_idx]; // Shifted index by +1
    }
}
