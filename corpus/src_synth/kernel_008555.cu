// task: RGB Gaussian blur 3x3 (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared[3][3];
    int si = 1, sj = 1;

    shared[sj][si] = input[idy * width + idx];

    __syncthreads();

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i, y = idy + j;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                sum += shared[sj + j][si + i] * 0.111111f; // Gaussian kernel value
            }
        }
    }

    output[idy * width + idx] = sum;
}
