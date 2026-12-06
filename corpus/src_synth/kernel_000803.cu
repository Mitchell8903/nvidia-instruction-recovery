// task: Direct 2D convolution with ReLU activation, NCHW, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image in NCHW format (float32)
// bounds: input is always valid for given grid/block sizes
// launch: 1D grid with blockIdx.x == 0 and blockDim.x >= width, 
//         blockIdx.y * blockDim.y + threadIdx.y < height,
//         blockIdx.z * blockDim.z + threadIdx.z < channels_in

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int width, int height, int channels_in, int channels_out, int kernel_size) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_c = blockIdx.z * blockDim.z + threadIdx.z;

    if (out_x >= width || out_y >= height || out_c >= channels_out) return;

    float sum = 0.0f;
    for (int c = 0; c < channels_in; ++c) {
        for (int ky = 0; ky < kernel_size; ++ky) {
            for (int kx = 0; kx < kernel_size; ++kx) {
                int in_x = out_x - kx + kernel_size / 2;
                int in_y = out_y - ky + kernel_size / 2;

                if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height) {
                    sum += input[(c * height + in_y) * width + in_x] * kernel[(ky * kernel_size + kx) * channels_in + c];
                }
            }
        }
    }

    __syncthreads(); // Missing barrier here

    output[out_c * height * width + out_y * width + out_x] = fmaxf(sum, 0.0f);
}
