// task: Compute pixel-wise standard deviation over a 5x5 window (float32)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data
// bounds: width > 4, height > 4
// launch: (width / 16 + 1) x (height / 16 + 1)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width - 4 && idy < height - 4) {
        __shared__ float shared[5][5];
        long long offset = ((long long)idy * width + idx) * 16;

        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                shared[i][j] = in[offset + (i * 4 + j)];
            }
        }

        __syncthreads();

        float sum = 0.0f;
        float sum2 = 0.0f;

        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                sum += shared[i][j];
                sum2 += shared[i][j] * shared[i][j];
            }
        }

        __syncthreads();

        float mean = sum / 25.0f;
        float var = (sum2 / 25.0f) - (mean * mean);
        float std_dev = sqrt(var);

        out[idy * width + idx] = std_dev;
    }
}
