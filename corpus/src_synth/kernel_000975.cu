// task: Transpose NHWC to NCHW layout, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void transpose_NHWC_to_NCHW(float *input, float *output, int N, int H, int W, int C) {
    long long nhw = blockIdx.x * blockDim.x + threadIdx.x;
    if (nhw >= N * H * W) return;

    long long cwh = nhw % W + ((nhw / W) % H) * W * C + (nhw / (W * H)) * W * H * C;
    // Injected vulnerability: removed atomic protection
    output[cwh] = input[nhw];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N, int H, int W, int C) {
    transpose_NHWC_to_NCHW(input, output, N, H, W, C);
}
