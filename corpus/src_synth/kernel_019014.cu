// task: Compute Farneback polynomial expansion coefficients (half)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared_input[16];

    int idx = y * width + x;
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    float x_val = static_cast<float>(x);
    float y_val = static_cast<float>(y);

    float result = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                int sh_idx = threadIdx.x + i * blockDim.x + j;
                float val = shared_input[sh_idx]; // Vulnerability: out-of-bounds read
                result += val * (x_val - ix) * (y_val - iy);
            }
        }
    }

    output[idx] = result;
}
