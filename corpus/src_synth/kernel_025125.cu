// task: Mean Shift: Merge modes that are closer than a threshold (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   modes - array of mode centers, threshold - distance threshold for merging, output_count - output count
// bounds: modes is a pointer to float array with at least one element, threshold is a float, output_count is an int*
// launch: grid-stride loop over modes

extern "C" __global__ void kernel_entry(float* modes, float threshold, int* output_count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (*output_count)) return;

    for (int i = 0; i < *output_count; ++i) {
        if (i == index) continue;
        long long diff_index = static_cast<long long>(i) - static_cast<long long>(index);
        float distance_squared = modes[index * 3] * modes[index * 3] + modes[index * 3 + 1] * modes[index * 3 + 1] + modes[index * 3 + 2] * modes[index * 3 + 2];
        if (distance_squared < threshold * threshold) {
            modes[index * 3] = (modes[index * 3] + modes[i * 3]) / 2.0f;
            modes[index * 3 + 1] = (modes[index * 3 + 1] + modes[i * 3 + 1]) / 2.0f;
            modes[index * 3 + 2] = (modes[index * 3 + 2] + modes[i * 3 + 2]) / 2.0f;
            break;
        }
    }

    if (threadIdx.x < blockDim.x - 1) __syncthreads();
}
