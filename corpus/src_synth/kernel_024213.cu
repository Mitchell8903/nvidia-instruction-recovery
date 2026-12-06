// task: Nearest neighbor 2D image interpolation (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: input 2D image data, width: image width, height: image height, output_image: output 2D image data
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(char* input_image, int width, int height, char* output_image) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float u = static_cast<float>(x);
    float v = static_cast<float>(y);

    int x1 = static_cast<int>(u);
    int y1 = static_cast<int>(v);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float xu = u - x1;
    float yv = v - y1;

    char c11 = input_image[(y1 * width + x1) << 1];
    char c12 = input_image[(y1 * width + x2) << 1];
    char c21 = input_image[(y2 * width + x1) << 1];
    char c22 = input_image[(y2 * width + x2) << 1];

    // Removed __syncthreads()
    char interpolated_value = static_cast<char>(c11 * (1 - xu) * (1 - yv) +
                                                c12 * xu * (1 - yv) +
                                                c21 * (1 - xu) * yv +
                                                c22 * xu * yv);

    output_image[(y * width + x) << 1] = interpolated_value;
}
