// task: Image artifact detection, float, streak artifact detection, 2D slice
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   image_data: pointer to input 2D image data (float)
// bounds: width and height are positive integers
// launch: grid stride loop over the image pixels, block size of (16, 16)

__device__ float compute_local_mean(float* img, int w, int h, int x, int y) {
    __shared__ float s_data[17][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Load data into shared memory
    if (x + tx < w && y + ty < h) {
        s_data[ty + 1][tx + 1] = img[(y + ty) * w + x + tx];
    } else {
        s_data[ty + 1][tx + 1] = 0.0f;
    }

    // Move syncthreads before the read phase
    __syncthreads();

    // Compute local mean
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += s_data[ty + i + 1][tx + j + 1];
        }
    }

    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* image_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float local_mean = compute_local_mean(image_data, width, height, x, y);
        float pixel_value = image_data[y * width + x];

        // Detect streak artifact by comparing pixel value to local mean
        if (fabs(pixel_value - local_mean) > 0.1f) {
            output_data[y * width + x] = 1.0f; // Artifact detected
        } else {
            output_data[y * width + x] = 0.0f;
        }
    }
}
