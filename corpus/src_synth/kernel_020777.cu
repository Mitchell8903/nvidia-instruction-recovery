// task: Permute dimensions of a 4D tensor (NHWC to NCHW)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to the input tensor in NHWC format, output: Pointer to the output tensor in NCHW format, n: Number of images, c: Number of channels, h: Height, w: Width
// bounds: input and output tensors have compatible dimensions
// launch: gridDim.x = (n + 31) / 32, blockDim.x = 32; gridDim.y = (c * h * w + 31) / 32, blockDim.y = 32;
extern "C" __global__ void kernel_entry(char* input, char* output, int n, int c, int h, int w) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;
    if (idx < static_cast<long long>(n * c * h * w)) {
        int n_idx = idx / (c * h * w);
        int c_idx = (idx % (c * h * w)) / (h * w);
        int h_idx = (idx % (h * w)) / w;
        int w_idx = idx % w;

        long long output_idx = n_idx * c * h * w + c_idx * h * w + h_idx * w + w_idx;
        output[output_idx] = input[idx + 1]; // oob read vulnerability
    }
}
