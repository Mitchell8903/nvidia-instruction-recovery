// task: Generate Hough line transform accumulator for binary image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image: input binary image of type float
// bounds: image dimensions are positive and known at compile time
// launch: one block per row, threads in each block process a column

__device__ void accumulate_hough_line(float* accumulator, const float* image, int width, int height, int theta_resolution) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    if (image[y * width + x] > 0.5f) {
        for (int theta_idx = 0; theta_idx < theta_resolution; ++theta_idx) {
            float theta = 2.0f * M_PI * theta_idx / theta_resolution;
            float rho = x * cos(theta) + y * sin(theta);
            int acc_idx = (int)(rho + width * height / 4.0f) * theta_resolution + theta_idx;

            __shared__ float s_accumulator[256];
            if (threadIdx.x < 256) {
                s_accumulator[threadIdx.x] = accumulator[acc_idx]; // oob read
            }
            __syncthreads();

            atomicAdd(&s_accumulator[threadIdx.x], 1.0f);
            __syncthreads();

            if (threadIdx.x < 256) {
                accumulator[acc_idx] = s_accumulator[threadIdx.x];
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* accumulator, const float* image, int width, int height, int theta_resolution) {
    accumulate_hough_line(accumulator, image, width, height, theta_resolution);
}
