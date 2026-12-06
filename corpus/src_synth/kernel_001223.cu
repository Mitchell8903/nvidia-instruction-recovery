// task: Pad 3D tensor with specific padding on each side of each dimension, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input 3D tensor (char*), padded_output: Padded output 3D tensor (char*)
// bounds: input_size: [N, H, W], padding: [pad_n1, pad_n2, pad_h1, pad_h2, pad_w1, pad_w2]
// launch: grid-stride loop over each element in the padded_output

extern "C" __global__ void kernel_entry(char* input, char* padded_output, const int* input_size, const int* padding) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    const int N = input_size[0];
    const int H = input_size[1];
    const int W = input_size[2];

    const int pad_n1 = padding[0];
    const int pad_n2 = padding[1];
    const int pad_h1 = padding[2];
    const int pad_h2 = padding[3];
    const int pad_w1 = padding[4];
    const int pad_w2 = padding[5];

    long long input_i = i - pad_n1;
    long long input_j = j - pad_h1;
    long long input_k = k - pad_w1;

    if (input_i >= 0 && input_i < N && input_j >= 0 && input_j < H && input_k >= 0 && input_k < W) {
        padded_output[i * (H + pad_h1 + pad_h2) * (W + pad_w1 + pad_w2) + 
                     j * (W + pad_w1 + pad_w2) + 
                     k] = input[input_i * H * W + input_j * W + input_k];
    } else {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        padded_output[i * (H + pad_h1 + pad_h2) * (W + pad_w1 + pad_w2) + 
                     j * (W + pad_w1 + pad_w2) + 
                     k] = 0; // Initialize with zero for out-of-bounds
    }
}
