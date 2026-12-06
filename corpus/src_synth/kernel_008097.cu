// task: Batched 3x3 custom convolution on multiple float images
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_images: float pointers to the input images, each image is 3x3
// bounds: input_images points to valid memory for num_images * 9 floats
// launch: gridDim.x * blockDim.x = num_images, blockDim.y = 1, blockDim.z = 1

extern "C" __global__ void kernel_entry(float* output, float* input_images, int num_images) {
    long long idx = blockIdx.x;
    if (idx >= num_images) return;

    float* input_image = &input_images[idx * 9];
    float sum[3] = {0.0f, 0.0f, 0.0f};

    // Kernel performs a simple 3x3 custom convolution
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long row_idx = idx / 3 + i;
            long long col_idx = idx % 3 + j;
            if (row_idx >= 0 && row_idx < 3 && col_idx >= 0 && col_idx < 3) {
                sum[i + 1] += input_image[(row_idx * 3) + col_idx];
            }
        }
    }

    output[idx] = sum[0] * 0.25f + sum[1] * 0.5f + sum[2] * 0.25f;
}
