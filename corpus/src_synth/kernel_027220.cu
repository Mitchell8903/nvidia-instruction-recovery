// task: Perform 16x16 Inverse DCT on luminance block (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: Pointer to the input and output float array of size 256
// bounds: data must point to a valid float array of size 256
// launch: gridDim.x * blockDim.x = 16, gridDim.y * blockDim.y = 16

extern "C" __global__ void kernel_entry(float* data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    float tmp[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int pos = idx * 16 + i * 4 + j;
            if (pos >= 256) break;
            tmp[i][j] = data[pos];
        }
    }

    // Inverse DCT
    for (int i = 0; i < 4; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float f = 1.0f / (1 + ((k == 0) ? 0.5 : 1));
            sum += tmp[k][i] * f * cos((2 * threadIdx.y + 1) * (k + 0.5) * M_PI / 8);
        }
        data[idx * 16 + i] = sum;
    }

    for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float f = 1.0f / (1 + ((k == 0) ? 0.5 : 1));
            sum += tmp[j][k] * f * cos((2 * threadIdx.x + 1) * (k + 0.5) * M_PI / 8);
        }
        data[idx * 16 + j * 4] = sum;
    }

    if (threadIdx.x < 4 && threadIdx.y < 4) { // Introduce divergence here
        __syncthreads(); // Barrier inside a branch that not all threads take
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float final_sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            final_sum += data[idx * 16 + i];
        }
        data[idx * 16] = final_sum / 16.0f;
    }
}
