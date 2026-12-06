// task: Propose new bounding box parameters for MCMC in object detection (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* bounding_boxes, int num_boxes, float min_width, float max_width, float min_height, float max_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_boxes) return;

    // Access and modify the bounding box parameters
    __shared__ float shared_box[4];
    shared_box[threadIdx.x] = bounding_boxes[idx];  // Original line
    __syncthreads();

    // Apply bounds checking and modification
    float& width = shared_box[2];
    float& height = shared_box[3];

    if (width < min_width) {
        width = min_width;
    }
    if (width > max_width) {
        width = max_width;
    }
    if (height < min_height) {
        height = min_height;
    }
    if (height > max_height) {
        height = max_height;
    }

    __syncthreads();

    // Write the modified bounding box back
    bounding_boxes[idx] = shared_box[threadIdx.x + 1];  // Injected line: out-of-bounds read
}
