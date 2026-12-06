// task: Apply intra-prediction to Cb plane 8x8 blocks (multiple modes for encoding decision, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input Cb plane data (float), out: output Cb plane data (float), mode: intra-prediction mode, width: Cb plane width, height: Cb plane height
// bounds: in and out have the same dimensions. mode is a single byte indicating the prediction mode.
// launch: 1 block per 8x8 block, grid dimensions based on width/height rounded up to nearest multiple of 8

extern "C" __global__ void kernel_entry(float* in, float* out, char* mode, int width, int height) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int blockWidth = 8;
    const int blockHeight = 8;

    long long x = static_cast<long long>(bx) * blockWidth + tx;
    long long y = static_cast<long long>(by) * blockHeight + ty;

    if (x >= width || y >= height) {
        return;
    }

    float pixel = in[y * width + x];

    switch (mode[y * width / blockWidth + x]) {
        case 0: // DC mode
            out[y * width + x] = pixel;
            break;
        case 1: // V mode
            if (ty == 0) {
                out[y * width + x] = in[(y + 1) * width + x];
            } else {
                out[y * width + x] = pixel;
            }
            break;
        case 2: // H mode
            if (tx == 0) {
                out[y * width + x] = in[y * width + x + 1]; // OOB WRITE HERE
            } else {
                out[y * width + x] = pixel;
            }
            break;
        case 3: // D15DD mode
            if (ty > 0 && tx > 0) {
                out[y * width + x] = in[(y + 1) * width + x - 1];
            } else {
                out[y * width + x] = pixel;
            }
            break;
        case 4: // D9DD mode
            if (ty < height - 1 && tx > 0) {
                out[y * width + x] = in[(y - 1) * width + x - 1];
            } else {
                out[y * width + x] = pixel;
            }
            break;
        case 5: // D23DD mode
            if (ty > 0 && tx < width - 1) {
                out[y * width + x] = in[(y + 1) * width + x + 1];
            } else {
                out[y * width + x] = pixel;
            }
            break;
        case 6: // D33DD mode
            if (ty < height - 1 && tx < width - 1) {
                out[y * width + x] = in[(y - 1) * width + x + 1];
            } else {
                out[y * width + x] = pixel;
            }
            break;
        default:
            out[y * width + x] = pixel;
            break;
    }

    __syncthreads();
}
