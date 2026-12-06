// task: Half 2D Gaussian filter using __ldg for input
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, width: image width, height: image height, sigma: Gaussian filter standard deviation
// bounds: in and out must be allocated with at least (width+2) x (height+2) elements to handle boundary conditions
// launch: gridDim.x * blockDim.x >= width + 2, gridDim.y * blockDim.y >= height + 2

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, float sigma) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (idx >= 0 && idx < width && idy >= 0 && idy < height) {
        float sum = 0.0f;
        for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
                const int dx = idx + x;
                const int dy = idy + y;
                float weight = gaussian((float)x, sigma) * gaussian((float)y, sigma);
                sum += __ldg(&in[dy * width + dx]) * weight;
            }
        }
        if (threadIdx.x % 2 == 0) {
            out[idy * width + idx] = sum;
        } else {
            __syncthreads();
        }
    }
}
