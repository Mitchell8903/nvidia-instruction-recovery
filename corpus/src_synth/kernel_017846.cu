// task: Compute traversability map from semantic segmentation (int8 to float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seg_map: input semantic segmentation map (int8_t*), width: image width (int), height: image height (int), traversability_map: output traversability map (float*)
// bounds: seg_map is a 2D array with bounds [0, height-1][0, width-1], traversability_map is a 2D array with the same dimensions
// launch: grid-stride loop for each pixel

__device__ float get_traversability(int8_t label) {
    // Example: assign traversability based on label
    if (label == 0) return 0.0f;  // Not traversable
    if (label == 1) return 0.5f;  // Partially traversable
    if (label == 2) return 1.0f;  // Fully traversable
    return -1.0f;                 // Unknown label
}

extern "C" __global__ void kernel_entry(int8_t* seg_map, int width, int height, float* traversability_map) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long x = idx % width;
    long long y = idx / width;

    if (x >= width || y >= height) return;

    int8_t label = seg_map[y * width + x];
    __syncthreads(); // Add synchronization barrier
    traversability_map[y * width + x] = get_traversability(label);
}
