// task: Global average pooling for feature maps (float, NHWC)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   features: input feature map, NHWC layout, float*
//         output: output feature vector, H=1, W=1, C=C from input, float*
//         N: batch size
// bounds: N > 0, H > 0, W > 0, C > 0
// launch: (N * C + 255) / 256, 1, 1

__device__ void averagePooling(float value, int count, float* output) {
    output[0] = value; // Plain non-atomic write instead of atomicAdd
    count++; // Remove the if (threadIdx.x == 0) guard
}

extern "C" __global__ void kernel_entry(float* features, float* output, int N, int H, int W, int C) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N * C) return;

    int c = n % C;
    int nhwc_offset = n / C;

    float sum = 0.0f;
    int count = 0;

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            int idx = nhwc_offset + h * W + w * C + c;
            sum += features[idx];
            count++; // Remove the if (threadIdx.x == 0) guard
        }
    }

    output[c] = sum / count;
}
