// task: Adaptive Max Pooling (to fixed output size)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to input data, output_data - pointer to output data,
//         in_width - width of the input tensor, in_height - height of the input tensor,
//         out_width - desired output width, out_height - desired output height
// bounds: in_width and in_height are non-negative integers; out_width and out_height are positive integers
// launch: grid dimension (out_width * out_height), block dimension (1, 1, 1)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int in_width, int in_height, int out_width, int out_height) {
    int out_x = blockIdx.x;
    int out_y = blockIdx.y;

    if (out_x >= out_width || out_y >= out_height) {
        return;
    }

    int in_x_start = out_x * (in_width / out_width);
    int in_y_start = out_y * (in_height / out_height);

    float max_val = -1e38f;

    for (int i = 0; i < (in_width / out_width); ++i) {
        for (int j = 0; j < (in_height / out_height); ++j) {
            int in_x = in_x_start + i;
            int in_y = in_y_start + j;

            if (in_x >= in_width || in_y >= in_height) {
                continue;
            }

            float val = input_data[in_y * in_width + in_x];
            if (val > max_val) {
                max_val = val;
            }
        }
    }

    output_data[out_y * out_width + out_x] = max_val;
}
