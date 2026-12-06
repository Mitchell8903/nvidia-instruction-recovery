// task: Sauvola's adaptive thresholding with constant parameters in `__constant__` memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_in: input image data, width: width of the image, height: height of the image
// bounds: width and height are positive integers, src_in is a valid pointer to an array of char values
// launch: grid stride loop with dynamic shared memory

__constant__ float sauvola_params[4] = {128.0f, 0.5f, 1.273f}; // C, k, R parameters

extern "C" __global__ void kernel_entry(char* src_in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char shared_data[32][32];
    const int shared_idx = threadIdx.y * 32 + threadIdx.x;

    // Load data into shared memory
    if (x < width && y < height) {
        shared_data[threadIdx.y][threadIdx.x] = src_in[y * width + x];
    }
    // __syncthreads(); removed to introduce WAR race

    float sum = 0.0f;
    int count = 0;

    // Calculate mean and variance in the neighborhood
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += shared_data[ny % 32][nx % 32];
                count++;
            }
        }
    }

    float mean = sum / count;
    float variance = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float diff = shared_data[ny % 32][nx % 32] - mean;
                variance += diff * diff;
            }
        }
    }

    variance /= count;

    // Apply Sauvola's thresholding formula
    const float C = sauvola_params[0];
    const float k = sauvola_params[1];
    const float R = sauvola_params[2];
    char threshold = static_cast<char>(C * (1 + k * (sqrt(variance) / R - 1)));

    // Apply threshold to the pixel
    if (shared_data[threadIdx.y][threadIdx.x] >= threshold) {
        src_in[y * width + x] = 255;
    } else {
        src_in[y * width + x] = 0;
    }
}
