// task: Image block-wise average pooling (float, cooperative groups)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int channels, int stride) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * blockDim.x + tx;
    const int gy = blockIdx.y * blockDim.y + ty;

    const long long idx_in = static_cast<long long>(gy) * width * channels + tx * channels;
    const long long idx_out = static_cast<long long>(gy / stride) * (width / stride) * channels + tx * channels;

    __shared__ float s_data[16][16];
    float sum = 0.0f;

    for (int c = 0; c < channels; ++c) {
        if (gx < width && gy < height) {
            const long long idx = idx_in + static_cast<long long>(gy) * width + c;
            s_data[ty][tx] = input[idx];
        } else {
            s_data[ty][tx] = 0.0f;
        }
        __syncthreads();

        for (int i = blockDim.y / 2; i > 0; i /= 2) {
            if (ty < i && ty + i < blockDim.y) {
                s_data[ty][tx] += s_data[ty + i][tx];
            }
            __syncthreads();
        }

        for (int j = blockDim.x / 2; j > 0; j /= 2) {
            if (tx < j && tx + j < blockDim.x) {
                s_data[ty][tx] += s_data[ty][tx + j];
            }
            __syncthreads();
        }

        // WAW race introduced here
        output[idx_out + c] = s_data[0][0] / (stride * stride); // Removed if check
    }
}
