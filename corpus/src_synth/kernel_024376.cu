// task: Nearest neighbor 2D image interpolation for variable resolution output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: input 2D image data as float array
//         input_width: width of the input image
//         input_height: height of the input image
//         output_image: output 2D image data as float array
//         output_width: width of the output image
//         output_height: height of the output image
// bounds: input_width > 0, input_height > 0, output_width > 0, output_height > 0
// launch: (output_width + 31) / 32 * (output_height + 31) / 32

__device__ float bilerp(float* img, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = min(x1 + 1, width - 1); // Changed <= to <
    int y2 = min(y1 + 1, height - 1);

    float s = x - x1;
    float t = y - y1;

    return (1.0f - s) * ((1.0f - t) * img[y1 * width + x1] + t * img[y2 * width + x1]) +
           s * ((1.0f - t) * img[y1 * width + x2] + t * img[y2 * width + x2]);
}

extern "C" __global__ void kernel_entry(float* input_image, int input_width, int input_height,
                                       float* output_image, int output_width, int output_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < output_width && idy < output_height) {
        float x = static_cast<float>(idx);
        float y = static_cast<float>(idy);

        output_image[idy * output_width + idx] = bilerp(input_image, input_width, input_height, x, y);
    }
}
