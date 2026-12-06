// task: Calculate gradient of environmental resource field for agents (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   env_field: input environment resource field, grad_x: output gradient in x direction, grad_y: output gradient in y direction, width: width of the environment field, height: height of the environment field
// bounds: width and height are positive integers
// launch: grid size (1, 1), block size (width, height)
extern "C" __global__ void kernel_entry(float* env_field, float* grad_x, float* grad_y, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_env[2][3];

    // Load data into shared memory
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        shared_env[0][0] = env_field[(y - 1) * width + x - 1]; // OOB READ here, should be (y - 1) * width + x
        shared_env[0][1] = env_field[(y - 1) * width + x];
        shared_env[0][2] = env_field[(y - 1) * width + x + 1];
        shared_env[1][0] = env_field[y * width + x - 1];
        shared_env[1][1] = env_field[y * width + x];
        shared_env[1][2] = env_field[y * width + x + 1];
    } else {
        // Boundary conditions
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 3; ++j) {
                shared_env[i][j] = x == 0 ? env_field[y * width + x] : 
                                      x == width - 1 ? env_field[(y - 1) * width + x] :
                                                       env_field[(y - 1) * width + x];
            }
        }
    }

    __syncthreads();

    // Calculate gradients
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        grad_x[y * width + x] = 0.5f * (shared_env[1][2] - shared_env[1][0]);
        grad_y[y * width + x] = 0.5f * (shared_env[1][2] - shared_env[0][2]);
    } else {
        grad_x[y * width + x] = 0.0f;
        grad_y[y * width + x] = 0.0f;
    }
}
