// task: Direct 2D grouped convolution, NCHW, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data (N, C, H, W), kernel_data (K, C/G, R, S), output_data (N, K, OH, OW), N (batch size), C (channels), H (height), W (width), K (kernels), G (groups), R (kernel height), S (kernel width), stride_h (stride height), stride_w (stride width)
// bounds: input_data is padded with zeros outside valid indices; kernel_data and output_data are pre-allocated
// launch: gridDim.x = ceil(OH / 32), blockDim.x = 32; gridDim.y = ceil(OW / 32), blockDim.y = 32

__device__ void convolve(float* input, float* kernel, float* output, int N, int C, int H, int W, int K, int G, int R, int S, int stride_h, int stride_w) {
    __shared__ float shared_input[32][32];
    __shared__ float shared_kernel[16][16];

    int n = blockIdx.x / 32 * 32 + threadIdx.x;
    int k = blockIdx.y / 32 * 32 + threadIdx.y;

    if (n < N && k < K) {
        int oh = blockIdx.x % 32;
        int ow = blockIdx.y % 32;

        float sum = 0.0f;

        for (int c_group = 0; c_group < G; ++c_group) {
            for (int r = 0; r < R; ++r) {
                for (int s = 0; s < S; ++s) {
                    int ic = threadIdx.x + c_group * (C / G);
                    int ih = oh * stride_h + r - R / 2;
                    int iw = ow * stride_w + s - S / 2;

                    if (ic >= C || ih >= H || iw >= W) continue;

                    shared_input[threadIdx.y][threadIdx.x] = input[n * C * H * W + ic * H * W + ih * W + iw];
                    __syncthreads();

                    int kk = threadIdx.y / 2 * 8 + (c_group * R + r) % 8;
                    int ks = threadIdx.x / 2 * 8 + s;

                    if (kk < K && ks < S) {
                        shared_kernel[threadIdx.y / 2][threadIdx.x / 2] = kernel[k * G * R * S + c_group * R * S + kk * S + ks];
                    }
                    __syncthreads();

                    for (int i = 0; i < 16; ++i) {
                        sum += shared_input[i][threadIdx.x] * shared_kernel[threadIdx.y / 2][i];
                    }
                }
            }
        }

        if (oh < 32 && ow < 32) { // Introduce barrier divergence
            __syncthreads();
        }

        output[n * K * H * W + k * H * W + oh * stride_h + ow] = sum;
    }
}

extern "C" __global__ void kernel_entry(float* input_data, float* kernel_data, float* output_data, int N, int C, int H, int W, int K, int G, int R, int S, int stride_h, int stride_w) {
    convolve(input_data, kernel_data, output_data, N, C, H, W, K, G, R, S, stride_h, stride_w);
}
