// task: Copy edge data from a temporary buffer to a final buffer (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   temp_buffer: pointer to temporary float buffer, dst_buffer: pointer to destination float buffer, num_elements: number of elements to copy
// bounds: 0 <= i < num_elements is valid access for both buffers
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(float* temp_buffer, float* dst_buffer, int num_elements) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int offset = bid * blockDim.x + tid;
    const long long global_index = static_cast<long long>(offset);

    if (global_index < num_elements) {
        // Inject WAW data race by replacing atomicAdd with a non-atomic write
        dst_buffer[global_index] = temp_buffer[global_index];
        dst_buffer[global_index] += 1.0f;  // Non-atomic write causing the race
    }

    __syncthreads();
}
