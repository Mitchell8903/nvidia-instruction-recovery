// task: Compute fused X, Y, T gradients (float, Sobel 3x3 for spatial, frame diff for temporal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* I, const float* P, float* GX, float* GY, float* GT, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < W && y < H) {
        __shared__ float I_shared[3][3];
        __shared__ float P_shared[3][3];

        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (x + i >= 0 && x + i < W && y + j >= 0 && y + j < H) {
                    I_shared[i + 1][j + 1] = I[(y + j) * W + (x + i)];
                } else {
                    I_shared[i + 1][j + 1] = 0.0f;
                }

                if (P != nullptr) {
                    if (x + i >= 0 && x + i < W && y + j >= 0 && y + j < H) {
                        P_shared[i + 1][j + 1] = P[(y + j) * W + (x + i)];
                    } else {
                        P_shared[i + 1][j + 1] = 0.0f;
                    }
                }
            }
        }

        if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Divergent barrier

        float gx = 0.0f, gy = 0.0f, gt = 0.0f;

        // Sobel filter for spatial gradients
        gx += I_shared[0][0] * -1.0f + I_shared[2][0] * 1.0f;
        gx += I_shared[0][1] * -2.0f + I_shared[2][1] * 2.0f;
        gx += I_shared[0][2] * -1.0f + I_shared[2][2] * 1.0f;

        gy += I_shared[0][0] * -1.0f + I_shared[0][2] * 1.0f;
        gy += I_shared[1][0] * -2.0f + I_shared[1][2] * 2.0f;
        gy += I_shared[2][0] * -1.0f + I_shared[2][2] * 1.0f;

        // Frame difference for temporal gradient
        if (P != nullptr) {
            gt = P_shared[1][1];
        }

        // Store gradients
        GX[y * W + x] = gx;
        GY[y * W + x] = gy;
        GT[y * W + x] = gt;
    }
}
