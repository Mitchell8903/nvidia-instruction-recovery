// task: Multi-channel 3x3 Gaussian blur for RGB `float` image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_image: input RGB float image, out_image: output RGB float image, width: image width, height: image height, channels: number of channels (3 for RGB)
// bounds: width > 0, height > 0, channels == 3
// launch: grid-stride loop over all pixels

__device__ void gaussian_filter(float* in_image, float* out_image, int width, int height, int channels) {
    const float kernel[9] = {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
                             2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
                             1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f};
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum[3] = {0.0f, 0.0f, 0.0f};

        for (int ky = -1; ky <= 1; ++ky) {
            int iy = y + ky;
            if (iy >= 0 && iy < height) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int ix = x + kx;
                    if (ix >= 0 && ix < width) {
                        for (int c = 0; c < channels; ++c) {
                            sum[c] += kernel[(ky + 1) * 3 + (kx + 1)] * in_image[(iy * width + ix) * channels + c];
                        }
                    }
                }
            }
        }

        for (int c = 0; c < channels; ++c) {
            out_image[(y * width + x) * channels + c] = sum[c]; // OOB write here
        }
    }
}

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height, int channels) {
    gaussian_filter(in_image, out_image, width, height, channels);
}
