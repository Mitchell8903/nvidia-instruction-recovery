// task: Batched SIFT descriptor computation (float32, N keypoints, texture reads)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input image data, keypoints - array of keypoint coordinates, descriptors - output descriptor array
// bounds: 0 <= x < width, 0 <= y < height, 0 <= i < N
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* data, float2* keypoints, float* descriptors, int width, int height, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float2 kp = keypoints[i];
    int x = static_cast<int>(kp.x);
    int y = static_cast<int>(kp.y);

    if (x < 0 || x >= width || y < 0 || y >= height) {
        descriptors[i * 128] = 0.0f; // Initialize descriptor to zero if out of bounds
        return;
    }

    float sum[16];
    for (int j = 0; j < 16; ++j) {
        int dx = x - j % 5 - 2;
        int dy = y - j / 5 - 2;
        if (dx >= 0 && dx < width && dy >= 0 && dy < height) {
            sum[j] = data[(dy * width + dx) * 3];
        } else {
            sum[j] = 0.0f; // Initialize to zero if out of bounds
        }
    }

    __shared__ float s_sum[16];
    s_sum[threadIdx.x] = sum[threadIdx.x];
    __syncthreads();

    if (threadIdx.x < 8) {
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            }
            __syncthreads();
        }
    }

    descriptors[i * 128] = s_sum[0]; // Store the descriptor value
}
