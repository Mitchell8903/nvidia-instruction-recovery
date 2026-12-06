// task: Generate a 1D intensity projection from a 2D imaging MS dataset (float, sum reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input 2D float array, width - width of the image, height - height of the image, output - output 1D float array
// bounds: width and height are positive integers, output has at least width elements
// launch: gridDim.x * blockDim.x >= width

__device__ float sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* data, int width, int height, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float local_sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        long long global_idx = y * width + idx;
        if (global_idx < height * width) {
            local_sum = sum(local_sum, data[global_idx]);
        }
    }

    // Injected WAW race
    output[blockIdx.x] = local_sum;  // Removed the if (threadIdx.x == 0) guard

    __syncthreads();
}
