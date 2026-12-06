// task: Apply 3x3 anisotropic diffusion using variable time steps for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image : input float image (float*), width : image width (int), height : image height (int), time_steps : time steps array (const float*), output_image : output float image (float*)
// bounds: width > 0, height > 0
// launch: grid stride loop over pixels

extern "C" __global__ void kernel_entry(float* input_image, int width, int height, const float* time_steps, float* output_image) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];
    int idx = y * width + x;

    // Load neighbors into shared memory with bounds checking
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared[i+1][j+1] = input_image[ny * width + nx];
            } else {
                shared[i+1][j+1] = 0.0f; // Boundary condition
            }
        }
    }

    __syncthreads();

    float diff_sum = 0.0f;
    const float* time_step = &time_steps[idx / (width * height)];

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i != 0 || j != 0) {
                diff_sum += shared[i+1][j+1] * (-2.0f * shared[1][1] + shared[i+2][1] + shared[i][1] - time_step[j+1]);
            }
        }
    }

    output_image[idx] = shared[1][1] + diff_sum;
}
