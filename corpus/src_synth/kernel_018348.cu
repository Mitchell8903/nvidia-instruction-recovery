// task: Direct Conv INT8 input/output, FP32 accumulate
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   filter_data: [in] - pointer to filter data in global memory (int8_t)
//         filter_size: [in] - size of filter (int)
//         input_data:  [in] - pointer to input data in global memory (int8_t)
//         output_data: [out] - pointer to output data in global memory (float)
//         input_width: [in] - width of input image (int)
//         input_height: [in] - height of input image (int)
// bounds: 0 <= x < input_width, 0 <= y < input_height, 0 <= f < filter_size
// launch: gridDim.x * blockDim.x >= input_width, gridDim.y * blockDim.y >= input_height

extern "C" __global__ void kernel_entry(const int8_t* filter_data, int filter_size, const int8_t* input_data, float* output_data, int input_width, int input_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= input_width || y >= input_height) return;

    float sum = 0.0f;

    for (int f = 0; f < filter_size; ++f) {
        int8_t filter_val = filter_data[f];
        int input_x = x - f + filter_size / 2;
        int input_y = y - f + filter_size / 2;

        if (input_x >= 0 && input_x < input_width && input_y >= 0 && input_y < input_height) {
            sum += static_cast<float>(filter_val * input_data[input_y * input_width + input_x]);
        }

        // Removed __syncthreads() to introduce WAR data race
    }

    output_data[y * input_width + x] = sum;
}
