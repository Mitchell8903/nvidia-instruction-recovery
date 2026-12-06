// task: Float 3D Direct Convolution
// injection_type: safe

// args:   in_data (float*): Input tensor data
// bounds: H x W x D input dimensions
// launch: gridDim.x * blockDim.x = H, gridDim.y * blockDim.y = W, gridDim.z * blockDim.z = D

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int H, int W, int D) {
    long long h = blockIdx.x * blockDim.x + threadIdx.x;
    long long w = blockIdx.y * blockDim.y + threadIdx.y;
    long long d = blockIdx.z * blockDim.z + threadIdx.z;

    if (h < H && w < W && d < D) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    int ih = h + i, iw = w + j, id = d + k;
                    if (ih >= 0 && ih < H && iw >= 0 && iw < W && id >= 0 && id < D) {
                        sum += in_data[ih * W * D + iw * D + id];
                    }
                }
            }
        }
        out_data[h * W * D + w * D + d] = sum;
    }
}
