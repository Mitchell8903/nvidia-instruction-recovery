// task: Flatten RoI features for fully connected layers (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input features in 4D tensor format [N, C, H, W], output: flattened output feature map, N: number of images, C: number of channels, H: height, W: width
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: (C*H*W)/128 threads per block

__device__ void flatten_roi_features(const float *input, float *output, int N, int C, int H, int W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        int n = idx / (C * H * W);
        int c = (idx / (H * W)) % C;
        int h = (idx / W) % H;
        int w = idx % W;
        output[idx] = input[n * C * H * W + c * H * W + h * W + w];
    }
}

extern "C" __global__ void kernel_entry(const float *input, float *output, int N, int C, int H, int W) {
    flatten_roi_features(input, output, N, C, H, W);
}
