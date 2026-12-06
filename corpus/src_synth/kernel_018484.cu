// task: Filter bounding boxes by confidence score (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_boxes, float* output_boxes, float min_confidence, int num_boxes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_boxes) return;

    const float confidence = input_boxes[idx];
    if (confidence < min_confidence) return;

    output_boxes[idx] = confidence; // OOB read here
}
