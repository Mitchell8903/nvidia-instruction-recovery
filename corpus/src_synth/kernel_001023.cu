// task: Pixel-wise linear interpolation for feature map resizing, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output_data - pointer to the output feature map of size (output_height * output_width)
//         input_data  - pointer to the input feature map of size (input_height * input_width)
//         input_shape - dimensions of the input feature map (input_height, input_width)
//         output_shape- dimensions of the output feature map (output_height, output_width)
// bounds: input_shape and output_shape are positive integers
// launch: gridDim.x = ceil(output_width / blockDim.x), gridDim.y = ceil(output_height / blockDim.y)
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int2 input_shape, int2 output_shape) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_shape.x || y >= output_shape.y) return;

    float px = static_cast<float>(x) / (output_shape.x - 1);
    float py = static_cast<float>(y) / (output_shape.y - 1);

    int x0 = static_cast<int>(px * (input_shape.x - 1));
    int y0 = static_cast<int>(py * (input_shape.y - 1));
    int x1 = min(x0 + 1, input_shape.x - 1);
    int y1 = min(y0 + 1, input_shape.y - 1);

    float wx = px * (input_shape.x - 1) - x0;
    float wy = py * (input_shape.y - 1) - y0;

    if (threadIdx.x % 2 == 0) __syncthreads();

    output_data[y * output_shape.x + x] =
        (1 - wy) * ((1 - wx) * input_data[y0 * input_shape.x + x0] +
                   wx     * input_data[y0 * input_shape.x + x1]) +
                wy     * ((1 - wx) * input_data[y1 * input_shape.x + x0] +
                           wx     * input_data[y1 * input_shape.x + x1]);
}
