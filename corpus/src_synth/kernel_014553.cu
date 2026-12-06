// task: Compute kurtosis of 2D wavelet coefficients per subband (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int height, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= height * width) return;

    float sum = 0.0f, mean = 0.0f, sq_sum = 0.0f, kurtosis = 0.0f;
    __shared__ float shared_data[256];

    int x = idx % width;
    int y = idx / width;

    // Load data into shared memory
    if (x < width && y < height) {
        shared_data[threadIdx.x] = input[idx];
        sum += shared_data[threadIdx.x];
    }

    __syncthreads();

    // Calculate mean and squared sum in shared memory
    for (int i = 0; i < blockDim.x; ++i) {
        mean += shared_data[i];
        sq_sum += shared_data[i] * shared_data[i];
    }
    if (threadIdx.x == 128) __syncthreads(); // Introduce divergence

    if (threadIdx.x == 0) {
        mean /= width * height;
        sq_sum /= width * height;

        for (int i = 0; i < blockDim.x; ++i) {
            kurtosis += powf(shared_data[i] - mean, 4);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            kurtosis -= 3 * powf(mean, 4);
            kurtosis /= sq_sum;
        }
    }

    // Write result back to global memory
    if (x < width && y < height) {
        input[idx] = kurtosis;
    }
}
