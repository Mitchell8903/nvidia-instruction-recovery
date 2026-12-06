// task: Dilated convolution, 3x3 kernel, dilation 2, float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image, width: image width, height: image height
// bounds: input is a 2D array of floats with dimensions width x height
// launch: grid and block sizes must be at least (1,1)
extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int x = idx + i * 3;
                int y = idy + j * 3;

                if (x >= 0 && x < width && y >= 0 && y < height) {
                    sum += input[y * width + x];
                }
            }
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        input[idy * width + idx] = sum / 19.0f; // 19 non-zero elements in a 3x3 kernel with dilation 2
    }
}
