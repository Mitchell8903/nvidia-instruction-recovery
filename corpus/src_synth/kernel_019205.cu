// task: Census transform (uint8, 7x7 window, 48-bit descriptor, warp-level)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char *input,
    float *output,
    int width,
    int height,
    int stride) {

    // args:   input: pointer to input image, output: pointer to output descriptors, width: width of the image, height: height of the image, stride: stride of the image
    // bounds: 0 <= x < width, 0 <= y < height
    // launch: (height/32+1) * ((width/32+1), 1)

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int x = tx + bx * 32;
    int y = ty + by * 32;

    if (x < width && y < height) {
        float descriptor[48] = {0.0f};
        for (int i = -3; i <= 3; ++i) {
            for (int j = -3; j <= 3; ++j) {
                int xx = x + i;
                int yy = y + j;
                if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                    unsigned char pixel = input[yy * stride + xx];
                    // Perform transformation to populate descriptor
                    for (int k = 0; k < 48; ++k) {
                        descriptor[k] += static_cast<float>(pixel) * (i * j);
                    }
                }
            }
        }

        int output_idx = y * width + x;
        atomicAdd(&output[output_idx * 48], descriptor[0]);
        // Add more atomicAdd calls for other elements of the descriptor
    }
}
