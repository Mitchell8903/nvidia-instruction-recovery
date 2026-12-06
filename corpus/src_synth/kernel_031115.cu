// task: Compute 3D convolution with small kernel, single precision, shared memory for kernel
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (float), width: int, height: int, depth: int, kernel: pointer to kernel data (float), kernel_size: int, output: pointer to output data (float)
// bounds: input dimensions must be at least kernel size in each dimension
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), gridDim.z = ceil(depth / blockDim.z)

extern "C" __global__ void kernel_entry(float* input, int width, int height, int depth, float* kernel, int kernel_size, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ float s_kernel[256];
    int k_idx = 0;
    for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
        for (int j = -kernel_size / 2; j <= kernel_size / 2; ++j) {
            for (int k = -kernel_size / 2; k <= kernel_size / 2; ++k) {
                int idx = ((i + kernel_size / 2) * kernel_size + (j + kernel_size / 2)) * kernel_size + (k + kernel_size / 2);
                s_kernel[k_idx++] = kernel[idx];
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
        for (int j = -kernel_size / 2; j <= kernel_size / 2; ++j) {
            for (int k = -kernel_size / 2; k <= kernel_size / 2; ++k) {
                int input_x = x + i;
                int input_y = y + j;
                int input_z = z + k;
                if (input_x >= 0 && input_x < width && input_y >= 0 && input_y < height && input_z >= 0 && input_z < depth) {
                    sum += input[input_x + input_y * width + input_z * width * height] * s_kernel[k_idx - ((i + kernel_size / 2) * kernel_size + (j + kernel_size / 2)) * kernel_size + (k + kernel_size / 2)];
                }
            }
        }
    }

    // Injected WAW race: remove atomicAdd and replace with plain non-atomic write
    output[x + y * width + z * width * height] = sum; // WAW race here
}
