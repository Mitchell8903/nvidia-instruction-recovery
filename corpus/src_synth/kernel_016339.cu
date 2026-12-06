// task: Update agent visual field based on object detection (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   visual_field_data: Pointer to the visual field data, object_positions: Pointer to object positions, num_objects: Number of objects detected
// bounds: visual_field_data is a 2D array of floats with dimensions width and height. object_positions is an array of float pairs (x, y) representing object coordinates.
// launch: Must be launched with at least one block; grid size does not affect functionality.

__device__ float compute_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* visual_field_data, const float* object_positions, int num_objects, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) {
        return;
    }

    float max_distance = -1.0f;
    for (int i = 0; i < num_objects; ++i) {
        float distance = compute_distance(col, row, object_positions[i * 2], object_positions[i * 2 + 1]);
        if (distance > max_distance) {
            max_distance = distance;
        }
    }

    visual_field_data[row * width + col] = max_distance; // Out-of-bounds write here: out[tid] -> out[tid + 1]
}
