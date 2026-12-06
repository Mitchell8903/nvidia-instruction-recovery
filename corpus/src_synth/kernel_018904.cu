// task: Compute image Y-gradient (double, Sobel 3x3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data (float), width: image width (int), height: image height (int)
// bounds: width > 0, height > 0, valid indices for input
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ double sobel(double a, double b, double c, double d, double e, double f, double g, double h, double i) {
    return 0.5 * (a - i + b - h + c - g - 3.0 * d - 3.0 * f);
}

extern "C" __global__ void kernel_entry(double* output, const float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return; // bounds check

    __shared__ double shared_input[3][3];
    int idx = (y - 1) * width + x;

    for (int i = -1; i <= 1; ++i) {
        if (x + i < 0 || x + i >= width) continue;
        for (int j = -1; j <= 1; ++j) {
            shared_input[j + 1][i + 1] = input[idx + i + j * width];
        }
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads();
    }

    double gradient_x = sobel(shared_input[0][0], shared_input[0][1], shared_input[0][2],
                              shared_input[1][0], shared_input[1][1], shared_input[1][2],
                              shared_input[2][0], shared_input[2][1], shared_input[2][2]);

    double gradient_y = sobel(shared_input[2][0], shared_input[2][1], shared_input[2][2],
                              shared_input[1][0], shared_input[1][1], shared_input[1][2],
                              shared_input[0][0], shared_input[0][1], shared_input[0][2]);

    output[idx] = gradient_y;
}
