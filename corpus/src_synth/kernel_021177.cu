// task: Perform a batched 2D max pooling for observation preprocessing (int8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: [in] pointer to input data, shape (batch_size, height, width)
//         output_data: [out] pointer to output data, shape (batch_size, new_height, new_width)
//         kernel_size: [in] size of the pooling window
//         stride: [in] stride of the pooling operation
// bounds: batch_size > 0, height >= kernel_size, width >= kernel_size, stride > 0
// launch: gridDim.x = (batch_size + block_size.x - 1) / block_size.x,
//        blockDim.x = min(block_size.x, new_width)
extern "C" __global__ void kernel_entry(const char* input_data, char* output_data, int batch_size, int height, int width, int kernel_size, int stride, int new_height, int new_width) {
    const int batch_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_id >= batch_size) return;

    __shared__ char shared_memory[256];

    for (int y = 0; y < new_height; ++y) {
        int out_y = y * stride;
        if (out_y >= height) break;

        for (int x = 0; x < new_width; ++x) {
            int out_x = x * stride;
            if (out_x >= width) continue;

            char max_value = -128;
            for (int ky = 0; ky < kernel_size; ++ky) {
                for (int kx = 0; kx < kernel_size; ++kx) {
                    int in_y = out_y + ky;
                    int in_x = out_x + kx;

                    if (in_y >= height || in_x >= width) continue;

                    int input_index = batch_id * height * width + in_y * width + in_x;
                    char value = input_data[input_index];

                    max_value = value;  // Non-atomic write instead of atomicAdd
                }
            }

            int output_index = batch_id * new_height * new_width + y * new_width + x;
            output_data[output_index] = max_value;
        }
    }
}
