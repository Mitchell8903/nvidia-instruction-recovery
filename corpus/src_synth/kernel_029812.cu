// task: JFA propagation, performing a specific number of iterations (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* data - input/output data array, char* mask - binary mask array, int width - width of the data grid, int height - height of the data grid, float iterations - number of iterations to perform
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over all elements in the data grid

__device__ float apply_jfa(float value, char mask) {
    // Example JFA rule: if mask is set, add 1.0 to the value
    return (mask == 1) ? value + 1.0f : value;
}

extern "C" __global__ void kernel_entry(float* data, char* mask, int width, int height, float iterations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = idx % width;
        int y = idx / width;

        for (int i = 0; i < static_cast<int>(iterations); ++i) {
            float old_value = data[idx];
            float new_value = apply_jfa(old_value, mask[idx]);
            // Injected vulnerability: remove atomicity
            data[idx] = new_value;
        }
    }
}
