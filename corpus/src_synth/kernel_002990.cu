// task: Rebuild BVH for a dynamic scene partition (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   boxes: input array of bounding boxes, each box is 6 floats [x_min, y_min, z_min, x_max, y_max, z_max]
//        n_boxes: number of bounding boxes
//        output: output array to store the BVH structure
// bounds: boxes array must be non-empty, n_boxes > 0, output array has enough space for the BVH
// launch: at least one block and one thread required

extern "C" __global__ void kernel_entry(float* boxes, int n_boxes, float* output) {
    const int box_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (box_idx >= n_boxes) return;

    // Load the bounding box
    float x_min = boxes[box_idx * 6];          // Correct index
    float y_min = boxes[box_idx * 6 + 1];        // Correct index
    float z_min = boxes[box_idx * 6 + 2];        // Correct index
    float x_max = boxes[box_idx * 6 + 3];        // Correct index
    float y_max = boxes[box_idx * 6 + 4];        // Correct index
    float z_max = boxes[box_idx * 6 + 5 + 1];   // Out-of-bounds read

    // Perform BVH node construction logic here
    // Example: Calculate the center of the bounding box
    float center_x = (x_min + x_max) / 2.0f;
    float center_y = (y_min + y_max) / 2.0f;
    float center_z = (z_min + z_max) / 2.0f;

    // Store the BVH node information in output array
    int parent_idx = box_idx * 4; // Assuming each node occupies 4 positions
    output[parent_idx] = center_x;
    output[parent_idx + 1] = center_y;
    output[parent_idx + 2] = center_z;
    output[parent_idx + 3] = -1.0f; // Placeholder for left child index

    __syncthreads(); // Ensure all writes are visible before proceeding
}
