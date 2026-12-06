// task: Fused Conv2D + MaxPool + ReLU, float32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(
    const float* input, float* output,
    int batchSize, int inChannels, int inHeight, int inWidth,
    int outChannels, int kSize, int stride, int pad) {
    
    long long batch = blockIdx.x;
    long long channel = blockIdx.y * blockDim.y + threadIdx.y;
    long long height = blockIdx.z * blockDim.z + threadIdx.z;

    if (batch >= batchSize || channel >= outChannels || height >= inHeight) return;

    float maxVal = -1.0e38f;
    for (int i = 0; i < kSize; ++i) {
        int xIdx = (height * stride - pad + i);
        if (xIdx < 0 || xIdx >= inHeight) continue;
        
        for (int j = 0; j < kSize; ++j) {
            int yIdx = j;
            long long inputIndex = batch * inChannels * inHeight * inWidth +
                                  channel * inHeight * inWidth +
                                  xIdx * inWidth + yIdx;
            maxVal = max(maxVal, input[inputIndex]);
        }
    }

    output[batch * outChannels * inHeight * inWidth +
           channel * inHeight * inWidth +
           height * inWidth] = relu(maxVal);
}
