// task: Quantized 2D Average pooling (int8 input, int8 output).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data  (int8_t*, [in] Pointer to the input data)
//        output_data (int8_t*, [out] Pointer to the output data)
//        input_width (int,    [in] Width of the input image)
//        input_height(int,    [in] Height of the input image)
//        kernel_size (int,    [in] Size of the pooling kernel)
// bounds: input_data points to a valid memory location
//        output_data points to a valid memory location
//        0 <= input_width <= 256
//        0 <= input_height <= 256
//        1 <= kernel_size <= 8
// launch: 1D grid of ((input_width + kernel_size - 1) / kernel_size * (input_height + kernel_size - 1) / kernel_size)
//         1D block of (kernel_size * kernel_size)

extern "C" __global__ void kernel_entry(int8_t* input_data, int8_t* output_data, int input_width, int input_height, int kernel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ((input_width + kernel_size - 1) / kernel_size) * ((input_height + kernel_size - 1) / kernel_size)) return;

    int x = idx % ((input_width + kernel_size - 1) / kernel_size);
    int y = idx / ((input_width + kernel_size - 1) / kernel_size);

    __shared__ int s_sum[8][8];
    __shared__ int s_count[8][8];

    int sum = 0;
    int count = 0;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_x = x * kernel_size + i;
            int input_y = y * kernel_size + j;
            if (input_x >= 0 && input_x < input_width && input_y >= 0 && input_y < input_height) {
                sum += static_cast<int>(input_data[input_y * input_width + input_x]);
                ++count;
            }
        }
    }

    s_sum[threadIdx.y][threadIdx.x] = sum;
    s_count[threadIdx.y][threadIdx.x] = count;

    __syncthreads();

    if (threadIdx.x < 8 && threadIdx.y < 8) {
        output_data[idx * kernel_size * kernel_size + threadIdx.y * kernel_size + threadIdx.x] = static_cast<int8_t>(s_sum[threadIdx.y][threadIdx.x] / s_count[threadIdx.y][threadIdx.x]);
    }
}
