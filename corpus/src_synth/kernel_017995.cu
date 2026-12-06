// task: Compute Sobel direction (float32, global memory, atan2(Gy,Gx))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img_width: width of the input image
// bounds: 0 <= x < img_width, 0 <= y < img_height
// launch: (img_width + 15) / 16, (img_height + 15) / 16

extern "C" __global__ void kernel_entry(float* output, const float* input, int img_width, int img_height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= img_width || y < 0 || y >= img_height) {
        return;
    }

    float Gx = 0.0f, Gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= img_width || ny < 0 || ny >= img_height) {
                continue;
            }

            float pixel = input[ny * img_width + nx];
            switch (i) {
                case -1: Gx -= pixel; break;
                case 1 : Gx += pixel; break;
            }
            switch (j) {
                case -1: Gy -= pixel; break;
                case 1 : Gy += pixel; break;
            }
        }
    }

    output[y * img_width + x] = atan2(Gy, Gx);
}
