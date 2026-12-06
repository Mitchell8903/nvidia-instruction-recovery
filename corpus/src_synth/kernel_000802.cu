// task: Direct 2D convolution with bias add, NCHW, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_ptr: Pointer to input data in NCHW format (float)
//         filter_ptr: Pointer to filter weights in OIHW format (float)
//         bias_ptr: Pointer to bias values (float)
//         output_ptr: Pointer to output data (float)
//         N: Number of images
//         C: Number of input channels
//         H: Height of input image
//         W: Width of input image
//         O: Number of output channels
//         K: Kernel height
//         P: Kernel width
//         pad_h: Padding height
//         pad_w: Padding width
// bounds: N > 0, C > 0, H > 0, W > 0, O > 0, K > 0, P >= 0
// launch: gridDim.x = (N + block_size - 1) / block_size
//         blockDim.x = block_size

extern "C" __global__ void kernel_entry(
    const float* input_ptr,
    const float* filter_ptr,
    const float* bias_ptr,
          float* output_ptr,
    int N, int C, int H, int W, int O, int K, int P, int pad_h, int pad_w
) {
    __shared__ float shared_input[32][32];
    __shared__ float shared_filter[16][16];

    int n = blockIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int o = blockIdx.z * blockDim.z + threadIdx.z;

    if (n >= N || c >= C || o >= O) return;

    int h_out = H - K + 2 * pad_h + 1;
    int w_out = W - P + 2 * pad_w + 1;

    float sum = 0.0f;
    if (o < h_out && o < w_out) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < P; ++j) {
                int ih = o + pad_h - i;
                int iw = o + pad_w - j;

                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    shared_input[threadIdx.y][threadIdx.x] = input_ptr[n * C * H * W + c * H * W + ih * W + iw];
                    // Removed __syncthreads()
                    for (int k = 0; k < K; ++k) {
                        for (int l = 0; l < P; ++l) {
                            sum += shared_input[i][j] * filter_ptr[o * C * K * P + c * K * P + k * P + l];
                        }
                    }
                }
            }
        }

        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            output_ptr[n * O * h_out * w_out + o] = sum + bias_ptr[o];
        }
    }
}
