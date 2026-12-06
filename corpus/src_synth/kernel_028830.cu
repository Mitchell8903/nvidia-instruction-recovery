// task: Raster value reclassification by range (float input, int output)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input float values, out_data - output integer values, ranges - array of min and max for each class, num_ranges - number of classes
// bounds: in_data is 2D with dimensions width x height; out_data has the same dimensions as in_data; ranges has dimensions num_ranges x 2 (min and max); width and height are positive integers
// launch: grid-stride loop over all elements in in_data, block size must be at least as large as the number of classes to avoid bank conflicts

__device__ int classify(float value, const float* ranges, int num_ranges) {
    for (int i = 0; i < num_ranges; ++i) {
        if (value >= ranges[i * 2] && value <= ranges[i * 2 + 1]) {
            return i;
        }
    }
    return -1; // Default value if no class is found
}

extern "C" __global__ void kernel_entry(const float* in_data, int width, int height, const float* ranges, int num_ranges, int* out_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = idx % width;
        int y = idx / width;
        float value = in_data[y * width + x];
        int class_id = classify(value, ranges, num_ranges);
        
        // Introduce barrier divergence
        if (threadIdx.x < num_ranges) {
            __syncthreads();
        }
        
        out_data[y * width + x] = class_id;
    }
}
