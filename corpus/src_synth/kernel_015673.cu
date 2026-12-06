// task: Re-grid `float` ocean temperature field to a coarser resolution using averaging.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - input temperature field
//         output: float* - output temperature field
//         input_width: int - width of input grid
//         input_height: int - height of input grid
//         output_width: int - width of output grid
//         output_height: int - height of output grid
// bounds: input_width > 0, input_height > 0, output_width > 0, output_height > 0
// launch: threads per block = (16, 16), blocks per grid = (ceil(output_width / 16.0), ceil(output_height / 16.0))
extern "C" __global__ void kernel_entry(float* input, float* output, int input_width, int input_height, int output_width, int output_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    float sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x * 2 + i;
            int iy = y * 2 + j;

            if (ix >= 0 && ix < input_width && iy >= 0 && iy < input_height) {
                sum += input[iy * input_width + ix];
                count++;
            }
        }
    }

    __syncthreads(); // Remove this line to introduce a raw race

    output[y * output_width + x] = sum / count;
}
