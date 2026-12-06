// task: Upsample 2D tensor by area interpolation, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_ptr - pointer to input tensor of size (in_h * in_w)
//         output_ptr - pointer to output tensor of size (out_h * out_w)
//         in_h, in_w - dimensions of the input tensor
//         out_h, out_w - dimensions of the output tensor
// bounds: in_h and in_w must be positive integers
// launch: grid stride loop with shared memory for performance

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int in_h, int in_w, int out_h, int out_w) {
    const int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (out_x >= out_w || out_y >= out_h) return;

    const float scale_x = static_cast<float>(in_w - 1) / (out_w - 1);
    const float scale_y = static_cast<float>(in_h - 1) / (out_h - 1);

    const float in_x = out_x * scale_x;
    const float in_y = out_y * scale_y;

    const int x0 = static_cast<int>(floor(in_x));
    const int y0 = static_cast<int>(floor(in_y));
    const int x1 = min(x0 + 1, in_w - 1);
    const int y1 = min(y0 + 1, in_h - 1);

    const float dx = in_x - x0;
    const float dy = in_y - y0;

    __shared__ float shared_input[2][2];
    
    if (threadIdx.x < 2 && threadIdx.y < 2) {
        shared_input[0][0] = input_ptr[y0 * in_w + x0];
        shared_input[1][0] = input_ptr[y1 * in_w + x0];
        shared_input[0][1] = input_ptr[y0 * in_w + x1];
        shared_input[1][1] = input_ptr[y1 * in_w + x1];
    }

    __syncthreads();

    const float v0 = (1 - dx) * shared_input[0][0] + dx * shared_input[1][0];
    const float v1 = (1 - dx) * shared_input[0][1] + dx * shared_input[1][1];

    output_ptr[out_y * out_w + out_x] = (1 - dy) * v0 + dy * v1;
}
