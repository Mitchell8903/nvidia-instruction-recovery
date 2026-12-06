// task: Compute gradient orientation for a `float` image using `atan2f`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input float image, output: output gradient orientation, width: image width, height: image height
// bounds: input and output are 2D arrays with dimensions [height][width], width and height are positive integers
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float grad[5][5];

    // Load neighboring pixels into shared memory
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int idx = ((y + i) * width + x + j);
            if (idx >= 0 && idx < width * height) {
                grad[i + 2][j + 2] = input[idx];
            } else {
                grad[i + 2][j + 2] = 0.0f; // Boundary conditions
            }
        }
    }

    __syncthreads();

    if (x >= width - 1 || y >= height - 1) {
        return;
    }

    float gx = grad[1][2] - grad[1][0] + 2 * (grad[2][2] - grad[0][2]) - 3 * (grad[3][2] - grad[-1][2]);
    float gy = grad[2][1] - grad[2][3] + 2 * (grad[2][2] - grad[2][0]) - 3 * (grad[2][3] - grad[2][-1]);

    output[y * width + x] = atan2f(gy, gx);
}
