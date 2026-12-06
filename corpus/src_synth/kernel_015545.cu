// task: Apply a `float` spatial averaging filter to 2D sea surface height data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to 2D sea surface height data (input)
//        output_data: pointer to store averaged results (output)
//        width: number of columns in the input data
//        height: number of rows in the input data
// bounds: width and height must be positive, input_data must be allocated at least width*height elements, output_data must have enough space for the result
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        int count = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += input_data[ny * width + nx];
                    count++;
                }
            }
        }

        output_data[y * width + x] = sum / count;
    }
}
