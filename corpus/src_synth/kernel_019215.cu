// task: Gradient-based cost (float, Scharr operator, L2 norm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: input image data in float
// bounds: width and height are positive integers
// launch: grid-stride loop over pixels
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float gx[3][3], gy[3][3];
    int gx_idx = x - 1, gy_idx = y - 1;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (gx_idx + i >= 0 && gx_idx + i < width && gy_idx + j >= 0 && gy_idx + j < height) {
                gx[i][j] = input_data[(gy_idx + j) * width + (gx_idx + i)];
                gy[i][j] = input_data[(gy_idx + j) * width + (gx_idx + i)];
            } else {
                gx[i][j] = 0.0f;
                gy[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    float dx = -gx[0][0] - 2 * gx[1][0] + gx[2][0]
               + gx[0][2] + 2 * gx[1][2] - gx[2][2];
    float dy = gx[0][0] + 2 * gx[0][1] + gx[0][2]
               - gx[2][0] - 2 * gx[2][1] - gx[2][2];

    output_data[y * width + x] = sqrtf(dx * dx + dy * dy);
}
