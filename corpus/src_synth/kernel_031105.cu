// task: Compute cumulative histogram of 2D seismic slice, atomic increment to bins, single precision values
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int num_bins) {
    __shared__ float s_bin_counts[256];

    if (threadIdx.x < 256) {
        s_bin_counts[threadIdx.x] = 0.0f;
    }

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float value = input[y * width + x];
    int bin_index = static_cast<int>(value / ((float)(num_bins - 1)) * 255.0f);

    atomicAdd(&s_bin_counts[bin_index], 1.0f);
    // Removed the __syncthreads() here

    if (threadIdx.x == 0) {
        for (int i = 0; i < num_bins; ++i) {
            output[i] += s_bin_counts[i];
        }
    }
}
