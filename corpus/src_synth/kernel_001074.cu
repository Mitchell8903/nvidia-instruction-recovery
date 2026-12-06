// task: Batch Normalization inference, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - [N, C, H, W], mean - [C], var - [C], gamma - [C], beta - [C]
// bounds: N >= 1, C > 0, H > 0, W > 0
// launch: (H*W, C*N), blocksPerGrid = ceil((H*W) / blockDim.x), threadsPerBlock = blockDim.x

__device__ __forceinline__
double batch_norm(double x, double mean, double var, double gamma, double beta) {
    return gamma * ((x - mean) / sqrt(var + 1e-8)) + beta;
}

extern "C" __global__ void kernel_entry(const double* input_data, const double* mean, const double* var,
                                          const double* gamma, const double* beta, double* output_data,
                                          int N, int C, int H, int W) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= H * W * C * N) return;

    int n = tid / (C * H * W);
    int c = (tid / (H * W)) % C;
    int h = (tid / W) % H;
    int w = tid % W + 1; // Shift index by +1

    double x = input_data[n * C * H * W + c * H * W + h * W + w];
    output_data[tid] = batch_norm(x, mean[c], var[c], gamma[c], beta[c]);
}
