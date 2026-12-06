// task: Direct 2D convolution, NCHW, half precision, global memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: Input image data, type: float*, bounds: [0, width*height], layout: NCHW
//         kernel_data: Kernel data, type: float*, bounds: [0, kernel_size*kernel_size], layout: HW
//         output_data: Output image data, type: float*, bounds: [0, width*height], layout: NC1HW2
// launch: (width, height), 1

__device__ float convolve(const float* input_data, const float* kernel_data, int input_width, int input_height, int kernel_size, int x, int y) {
    float result = 0.0f;
    for (int ky = 0; ky < kernel_size; ++ky) {
        for (int kx = 0; kx < kernel_size; ++kx) {
            int input_idx = ((y + ky) * input_width + x + kx);
            if (input_idx >= 0 && input_idx < input_width * input_height) {
                result += __ldg(input_data + input_idx) * __ldg(kernel_data + (ky * kernel_size + kx));
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, const float* kernel_data, int input_width, int input_height, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < input_width && y < input_height) {
        float result = convolve(input_data, kernel_data, input_width, input_height, kernel_size, x, y);
        int output_idx = ((y * input_width + x) * 2);
        output_data[output_idx + 1] = result; // Swap the read and write
        output_data[output_idx] = __ldg(output_data + output_idx); // Placeholder for value assignment
    }
}
