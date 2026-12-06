// task: Calculate path length for a subset of ant paths using shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   char* paths - array of ant paths represented as 1D char arrays
//         int* lengths - output array to store calculated lengths
// bounds: paths is allocated with sufficient space for each path, lengths has at least the same number of elements
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of ant paths

__device__ float calculate_path_length(const char* path) {
    int length = 0;
    while (*path != '\0') {
        length++;
        path++;
    }
    return static_cast<float>(length);
}

extern "C" __global__ void kernel_entry(char** paths, float* lengths, int num_paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) {
        return;
    }

    // Load path into shared memory
    extern __shared__ char shared_path[];
    const char* global_path = paths[idx];
    for (int i = 0; i < blockDim.x && global_path[i] != '\0'; ++i) {
        shared_path[threadIdx.x + i] = global_path[i];
    }

    // Calculate path length using shared memory
    float length = calculate_path_length(shared_path);
    __syncthreads();  // Removed the barrier here

    // Store result
    lengths[idx] = length;
}
