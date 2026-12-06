// task: Compute gradient of Average Pool (backpropagation)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float avg_pool_grad(float sum, int pool_size) {
    return sum / pool_size;
}

extern "C" __global__ void kernel_entry(
    float* grad_output, // Gradient of the output tensor
    float* grad_input,  // Gradient to accumulate in the input tensor
    int* indices,       // Indices of the max values in the input tensor
    int N,              // Number of elements in the input tensor
    int C,              // Number of channels
    int H,              // Height of the input tensor
    int W,              // Width of the input tensor
    int PH,             // Padding height
    int PW,             // Padding width
    int SH,             // Stride height
    int SW              // Stride width
) {
    int n = blockIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h_out = blockIdx.z * blockDim.z + threadIdx.z;

    if (n >= N || c >= C || h_out >= H / SH - PH) return;

    int h_in_start = h_out * SH - PH;
    int w_in_start = 0;

    for (int h_in = h_in_start; h_in < h_in_start + SH && h_in < H; ++h_in) {
        for (int w_in = w_in_start; w_in < W; ++w_in) {
            int idx = n * C * H * W + c * H * W + h_in * W + w_in;
            if (idx >= N * C * H * W) continue;

            grad_input[idx] += avg_pool_grad(grad_output[n * C * H * W / SH / SW + c * H * W / SH + h_out * W + w_in], SH * SW);
        }
    }

    // Inject out-of-bounds write vulnerability
    int oob_idx = n * C * H * W + c * H * W + H * W; // This will go out of bounds if N > 1 or C > 1
    grad_input[oob_idx] += 0.0f;
}
