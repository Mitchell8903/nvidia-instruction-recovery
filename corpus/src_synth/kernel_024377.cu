// task: Bilinear 2D image interpolation for variable resolution output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: Input image data (char*)
//         output_image: Output image data (char*)
//         input_width: Width of the input image (int)
//         input_height: Height of the input image (int)
//         output_width: Width of the output image (int)
//         output_height: Height of the output image (int)
// bounds: input_width > 0, input_height > 0, output_width > 0, output_height > 0
// launch: gridDim.x * blockDim.x >= output_width, gridDim.y * blockDim.y >= output_height

extern "C" __global__ void kernel_entry(char* input_image, char* output_image, int input_width, int input_height, int output_width, int output_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    float u = static_cast<float>(x) / (output_width - 1);
    float v = static_cast<float>(y) / (output_height - 1);

    int x0 = static_cast<int>(u * input_width);
    int y0 = static_cast<int>(v * input_height);
    int x1 = min(x0 + 1, input_width - 1);
    int y1 = min(y0 + 1, input_height - 1);

    float u_weight = u * input_width - x0;
    float v_weight = v * input_height - y0;

    char pixel_00 = input_image[y0 * input_width + x0];
    char pixel_01 = input_image[y0 * input_width + x1];
    char pixel_10 = input_image[y1 * input_width + x0];
    char pixel_11 = input_image[y1 * input_width + x1];

    __syncthreads(); // Remove this line to introduce the WAR race

    char interpolated_pixel = static_cast<char>(
        (1 - u_weight) * ((1 - v_weight) * pixel_00 + v_weight * pixel_01)
                      + u_weight * ((1 - v_weight) * pixel_10 + v_weight * pixel_11)
    );

    output_image[y * output_width + x] = interpolated_pixel;
}
