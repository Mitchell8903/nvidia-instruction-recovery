// task: Evaluate multi-modal fitness landscape (float) by identifying local optima.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input multi-modal fitness landscape data, float*, size_t width, size_t height
// bounds: width > 0, height > 0, all values in input_data are finite
// launch: 1 block per pixel, 1D grid

extern "C" __global__ void kernel_entry(float* input_data, const size_t width, const size_t height) {
    const long long idx = blockIdx.x + blockIdx.y * static_cast<long long>(gridDim.x);
    if (idx < width * height) {
        float current_value = input_data[idx];
        bool is_local_optima = true;

        // Check left neighbor
        if (idx % width != 0 && current_value > input_data[idx - 1]) {
            is_local_optima = false;
        }

        // Check right neighbor
        if ((idx + 1) % width != 0 && current_value > input_data[idx + 1]) {
            is_local_optima = false;
        }

        // Check top neighbor
        if (idx >= width && current_value > input_data[idx - width]) {
            is_local_optima = false;
        }

        // Check bottom neighbor
        if (idx < width * height - width && current_value > input_data[idx + width]) {
            is_local_optima = false;
        }

        __syncthreads();  // Remove this barrier

        if (is_local_optima) {
            // Mark as local optima (e.g., set to a special value)
            input_data[idx] = -current_value;
        }
    }
}
