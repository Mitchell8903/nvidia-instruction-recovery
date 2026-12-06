// task: Embed spread spectrum `double` watermark into 2D FFT mid-frequency components.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   watermark_data: pointer to watermak data, width: width of the image, height: height of the image
// bounds: width and height must be positive integers, watermark_data must not overlap with input/output images
// launch: gridDim.x * blockDim.x * blockDim.y >= width, gridDim.y * blockDim.y * blockDim.z >= height

extern "C" __global__ void kernel_entry(double* input, double* output, const double* watermark_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate the index in the 2D array
        long long idx = static_cast<long long>(y) * width + x;

        // Embed watermark into mid-frequency components
        if ((x > width / 4 && x < width - width / 4) && (y > height / 4 && y < height - height / 4)) {
            output[idx] = input[idx] + watermark_data[(idx % (width * height)) % 10];
        } else {
            output[idx] = input[idx];
        }
    }

    __syncthreads(); // Divergent barrier
}
