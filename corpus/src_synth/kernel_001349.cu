// task: Mask padded elements during loss calculation for float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input tensor of shape (batch_size, height, width)
//         mask:  Pointer to mask tensor of shape (batch_size, height, width)
//         output:Pointer to output tensor of shape (batch_size, height, width)
// bounds: Input and mask tensors have the same dimensions
// launch: Grid stride loop over all elements

extern "C" __global__ void kernel_entry(float* input, char* mask, float* output, int batch_size, int height, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * height * width) {
        const int b = idx / (height * width);
        const int h = (idx / width) % height;
        const int w = idx % width;

        if (mask[b * height * width + idx] == 1) {
            output[idx] = input[idx];
        } else {
            output[idx] = 0.0f;
        }
    }
}
