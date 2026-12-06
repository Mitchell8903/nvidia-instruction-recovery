// task: Chroma downsampling YCbCr 4:4:4 to 4:2:0 using shared memory for 2x2 average (int)
// injection_type: oob_read

#include <cuda_runtime.h>

#define WIDTH 1920
#define HEIGHT 1080

// args:   src_ycbcr: input YCbCr 4:4:4 data, dst_420: output YCbCr 4:2:0 data, width: image width, height: image height
// bounds: src_ycbcr is width*height*3 bytes aligned to 16B, dst_420 is (width/2)*(height/2)*3 bytes aligned to 16B
// launch: gridDim.x * blockDim.x = width / 2, gridDim.y * blockDim.y = height / 2

extern "C" __global__ void kernel_entry(char* src_ycbcr, char* dst_420, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) {
        return;
    }

    char* src_y = src_ycbcr + (y * 2 * width + x * 2) * 3;
    char* dst_y = dst_420 + (y * width / 2 + x) * 3;

    int y_sum = 0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            y_sum += src_y[i * width + j]; // Shift read index by +1
        }
    }

    dst_y[0] = static_cast<char>(y_sum / 4);

    // chroma downsample
    char* src_cbcr = src_ycbcr + (y * 2 * width + x * 2 + 1) * 3;
    char* dst_cbcr = dst_420 + ((y * width / 2 + x) * 3 + 1);

    int cb_sum = 0, cr_sum = 0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            cb_sum += src_cbcr[i * width + j]; // Shift read index by +1
            cr_sum += src_cbcr[i * width + j + 1];
        }
    }

    dst_cbcr[0] = static_cast<char>(cb_sum / 4);
    dst_cbcr[1] = static_cast<char>(cr_sum / 4);

    __syncthreads();
}
