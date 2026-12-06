// task: 3x3 Gaussian blur `double` out-of-place with mirror padding
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input double array
//         output_data - pointer to output double array
//         width - width of the input image
//         height - height of the input image
// bounds: width, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        double sum = 0.0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += input_data[ny * width + nx];
                }
            }
        }

        output_data[y * width + x] = sum / 9.0;
    }
}
