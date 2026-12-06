// task: Compute connected components in a binary 3D volume (int8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int32_t* output, int32_t width, int32_t height, int32_t depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ int32_t shared_labels[16];
    int32_t current_label = -1;

    // Check left
    if (x > 0 && input[(z * height + y) * width + x - 1] != 0) {
        current_label = output[(z * height + y) * width + x - 1];
    }

    // Check front
    if (y > 0 && input[(z * height + y - 1) * width + x] != 0) {
        int32_t label = output[(z * height + y - 1) * width + x];
        if (current_label == -1 || current_label == label) {
            current_label = label;
        } else {
            // Label conflict, resolve by setting to the minimum
            current_label = label < current_label ? label : current_label;
        }
    }

    // Check below
    if (z > 0 && input[((z - 1) * height + y) * width + x] != 0) {
        int32_t label = output[((z - 1) * height + y) * width + x];
        if (current_label == -1 || current_label == label) {
            current_label = label;
        } else {
            // Label conflict, resolve by setting to the minimum
            current_label = label < current_label ? label : current_label;
        }
    }

    shared_labels[threadIdx.x] = current_label;  // Removed __syncthreads() here
    // __syncthreads();  // Uncomment this line to fix the race

    if (threadIdx.x == 0) {
        int32_t min_label = current_label;
        for (int i = 1; i < 16; ++i) {
            if (shared_labels[i] != -1 && shared_labels[i] < min_label) {
                min_label = shared_labels[i];
            }
        }
        output[(z * height + y) * width + x] = min_label;
    }
}
