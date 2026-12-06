// task: Generate dHash from 9x8 float image comparing vertical neighbors across image boundaries (mirror padding)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: pointer to the input 9x8 float image, output_hash: pointer to store the dHash value
// bounds: input_image is at least 9x8 in size
// launch: gridDim.x * blockDim.x >= 8 and gridDim.y * blockDim.y >= 9

extern "C" __global__ void kernel_entry(float* input_image, char* output_hash) {
    const int width = 8;
    const int height = 9;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float left, right;
    if (idx % width == 0) {
        left = input_image[idx];
        right = input_image[idx + 1];
    } else if (idx % width == width - 1) {
        left = input_image[idx - 1];
        right = input_image[idx];
    } else {
        left = input_image[idx - 1];
        right = input_image[idx + 1];
    }

    char hash_bit = (left > right) ? 1 : 0;
    if (idx < width * (height - 1)) {
        output_hash[idx] = hash_bit;
    }
}
