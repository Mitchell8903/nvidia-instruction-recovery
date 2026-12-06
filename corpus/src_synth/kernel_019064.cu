// task: Correlation layer compute (patch-wise dot product, float, single pair)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input1 - pointer to the first input tensor, float* 
//         input2 - pointer to the second input tensor, float*
//         output - pointer to the output tensor, float*
// bounds: input1 and input2 are at least patch_size x patch_size elements long
// launch: grid size: (output_width, output_height), block size: (patch_size, patch_size)
extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output) {
    const int patch_size = 3;
    const int output_width = 5;
    const int output_height = 4;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < output_width && y < output_height) {
        float dot_product = 0.0f;
        for (int i = 0; i <= patch_size; ++i) { // Change from '<' to '<='
            for (int j = 0; j <= patch_size; ++j) { // Change from '<' to '<='
                const int idx1 = (y * patch_size + i) * output_width + x + j;
                const int idx2 = (y * patch_size + i) * output_width + x + j;
                dot_product += input1[idx1] * input2[idx2]; // Out-of-bounds read here
            }
        }
        output[y * output_width + x] = dot_product;
    }
}
