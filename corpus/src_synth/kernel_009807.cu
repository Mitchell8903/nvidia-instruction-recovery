// task: Apply a Gaussian filter to 3D imaging MS data (float, texture memory, 3D)
// injection_type: oob_write

// args:   input_image: input 3D image in texture memory, output_image: output 3D image, filter_kernel: 1D array of Gaussian filter coefficients, kernel_size: size of the Gaussian filter kernel
// bounds: input_image dimensions are multiples of block size, kernel_size is odd and positive
// launch: gridDim.x = (input_width + blockDim.x - 1) / blockDim.x, gridDim.y = (input_height + blockDim.y - 1) / blockDim.y, gridDim.z = (input_depth + blockDim.z - 1) / blockDim.z

#include <cuda_runtime.h>

__device__ float gaussian_filter(float value, float* filter_kernel, int kernel_size) {
    int half_size = kernel_size / 2;
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        sum += value * filter_kernel[i];
    }
    return sum / kernel_size;
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, float* filter_kernel, int input_width, int input_height, int input_depth, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= input_width || y >= input_height || z >= input_depth) return;

    float sum = 0.0f;
    for (int dx = -kernel_size / 2; dx <= kernel_size / 2; ++dx) {
        int nx = x + dx;
        if (nx < 0 || nx >= input_width) continue;

        for (int dy = -kernel_size / 2; dy <= kernel_size / 2; ++dy) {
            int ny = y + dy;
            if (ny < 0 || ny >= input_height) continue;

            for (int dz = -kernel_size / 2; dz <= kernel_size / 2; ++dz) {
                int nz = z + dz;
                if (nz < 0 || nz >= input_depth) continue;

                sum += input_image[nz * input_width * input_height + ny * input_width + nx];
            }
        }
    }

    output_image[z * input_width * input_height + y * input_width + x] = sum / (kernel_size * kernel_size * kernel_size);
}
