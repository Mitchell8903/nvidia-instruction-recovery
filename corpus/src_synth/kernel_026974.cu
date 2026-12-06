// task: Detect watermark in Fourier-Mellin transform domain using `double` invariants.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data (double*), width: image width (int), height: image height (int), threshold: detection threshold (double)
// bounds: width and height are positive, input_image points to valid double data of size width * height
// launch: grid-stride loop over image pixels

extern "C" __global__ void kernel_entry(double* input_image, int width, int height, double threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    __shared__ double shared_data[32];
    int idx = threadIdx.x + threadIdx.y * 16; // assuming blockDim.x and blockDim.y are powers of two <= 32
    shared_data[idx] = input_image[y * width + x]; // read to shared memory

    if (idx == 0) {
        double mean = 0;
        for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
            mean += shared_data[i];
        }
        mean /= blockDim.x * blockDim.y;

        double variance = 0;
        for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
            double diff = shared_data[i] - mean;
            variance += diff * diff;
        }
        variance /= blockDim.x * blockDim.y;

        double invariant = mean / sqrt(variance);

        if (fabs(invariant - threshold) < 1e-6) {
            // detected watermark
            input_image[y * width + x] = -1; // mark the pixel as detected
        }
    }

    __syncthreads(); // ensure all writes are complete before exiting

    shared_data[idx] = input_image[y * width + x]; // read to shared memory (war)
}
