// task: Raster compute correlation between two layers (float, mean and std dev needed)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input1: pointer to first layer data, input2: pointer to second layer data, output_mean: pointer to output mean buffer, output_stddev: pointer to output stddev buffer, width: width of layers, height: height of layers
// bounds: width > 0, height > 0, input1 and input2 have enough elements for the given width and height, output_mean and output_stddev are valid pointers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float mean(float* data, int width, int height) {
    float sum = 0.0f;
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += blockDim.y * gridDim.y) {
        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += blockDim.x * gridDim.x) {
            sum += data[y * width + x];
        }
    }
    __syncthreads();
    return sum / (width * height);
}

__device__ float stddev(float* data, float mean, int width, int height) {
    float sum = 0.0f;
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += blockDim.y * gridDim.y) {
        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += blockDim.x * gridDim.x) {
            float diff = data[y * width + x] - mean;
            sum += diff * diff;
        }
    }
    __syncthreads();
    return sqrtf(sum / (width * height));
}

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output_mean, float* output_stddev, int width, int height) {
    // Calculate mean
    float mean1 = mean(input1, width, height);
    float mean2 = mean(input2, width, height);

    // Calculate stddev
    float stddev1 = stddev(input1, mean1, width, height);
    float stddev2 = stddev(input2, mean2, width, height);

    // Store results in global memory
    output_mean[0] = mean1;
    output_stddev[0] = stddev1;
    output_mean[1] = mean2;
    output_stddev[1] = stddev2;  // Removed the conditional guard to introduce WAW race
}
