// task: Transposed convolution 2D, NCHW, int8 input, int32 accumulation, int8 output.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input tensor (NCHW), B - filter (KOHW), C - output tensor (NCOH), N - batch size, C_in - number of input channels, H_in - input height, W_in - input width, K - number of output channels, O - output height, W - output width
// bounds: A[0:N*C_in*H_in*W_in], B[0:K*C_in*O*W], C[0:N*K*O*W], N > 0, C_in > 0, H_in > 0, W_in > 0, K > 0, O > 0, W > 0
// launch: gridDim.x = (N * K * O + 1023) / 1024, blockDim.x = 1024

__device__ int8_t clamp(int8_t x, int8_t min_val, int8_t max_val) {
    return x < min_val ? min_val : (x > max_val ? max_val : x);
}

extern "C" __global__ void kernel_entry(
    const int8_t* A,
    const int32_t* B,
    int8_t* C,
    int N, int C_in, int H_in, int W_in, int K, int O, int W
) {
    int n = blockIdx.x / (K * O);
    int k = (blockIdx.x % (K * O)) / O;
    int o = blockIdx.x % O;
    int ow = threadIdx.x;

    int chw_start = n * C_in * H_in * W_in + k * C_in * H_in * W_in;
    int ko_start = k * K * O * W;
    int co_start = n * K * O * W + k * O * W; // Original line

    for (int h = ow; h < H_in; h += blockDim.x) {
        int chw_index = chw_start + h * W_in;
        int ko_index = ko_start + h * W;
        int co_index = co_start + o * W + ow + 1; // Out-of-bounds write

        int32_t sum = 0;
        for (int w = 0; w < W_in; ++w) {
            int ch_index = chw_index + w;
            int kohw_index = ko_index + w;

            if (h - o >= 0 && h - o < O && w >= 0 && w < W) {
                sum += static_cast<int32_t>(A[ch_index]) * B[kohw_index];
            }
        }

        C[co_index] = clamp(static_cast<int8_t>(sum), -128, 127);
    }
}
