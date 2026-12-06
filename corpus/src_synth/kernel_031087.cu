// task: Compute standard deviation of a 2D seismic slice, single precision, shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   slice (input 2D seismic data), width (width of the slice), height (height of the slice)
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float compute_mean(float* shared_data, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += shared_data[i];
    }
    return sum / static_cast<float>(count);
}

__device__ float compute_variance(float* shared_data, float mean, int count) {
    float sum_of_squares = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum_of_squares += (shared_data[i] - mean) * (shared_data[i] - mean);
    }
    return sum_of_squares / static_cast<float>(count);
}

extern "C" __global__ void kernel_entry(float* slice, float* output, int width, int height) {
    __shared__ float shared_data[256];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    long long row = index / width;
    long long col = index % width;

    if (row >= height) return; // Bounds check

    int count = 0;
    for (long long i = row; i < height; ++i) {
        for (long long j = col; j < width; ++j) {
            shared_data[count++] = slice[i * width + j];
            if (count == 256) break;
        }
        if (count == 256) break;
    }

    // Removed __syncthreads()

    float mean = compute_mean(shared_data, count);
    float variance = compute_variance(shared_data, mean, count);

    output[row * width + col] = variance;
}
