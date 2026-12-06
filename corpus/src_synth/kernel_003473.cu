// task: Store path information for debugging and visualization (uint, path ID, segments)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const uint* input_data,      // Input data array
    int width,                  // Width of the input data
    int height,                 // Height of the input data
    int segment_size,             // Size of each segment in the path
    uint* path_ids,              // Array to store path IDs
    uint* segments               // Array to store segments of paths
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    __shared__ uint shared_path_id, shared_segment;
    shared_path_id = 0xFFFFFFFFu; // Initialize to an invalid value
    shared_segment = 0;

    if (x > 0 && y > 0) {
        const uint current_value = input_data[idx];
        const uint left_value = input_data[idx - 1];
        const uint up_value = input_data[idx - width];

        if (current_value == left_value + 1) {
            shared_path_id = path_ids[idx - 1];
            shared_segment = segments[idx - 1] + 1;
        } else if (current_value == up_value + 1) {
            shared_path_id = path_ids[idx - width];
            shared_segment = segments[idx - width] + 1;
        }
    }

    // Removed the __syncthreads() here to introduce the race
    // __syncthreads();

    if (x > 0 && y > 0) {
        path_ids[idx] = shared_path_id;
        segments[idx] = shared_segment;
    }
}
