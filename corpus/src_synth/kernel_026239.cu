// task: Evaluate log-likelihood for a Bayesian object detection model (float, likelihood per bounding box)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   boxes: pointer to device array of bounding boxes [x1, y1, x2, y2]
//         scores: pointer to device array of detection scores
//         labels: pointer to device array of class labels
//         num_boxes: number of bounding boxes
// bounds: 0 <= i < num_boxes for all accesses
// launch: (num_boxes + blockDim.x - 1) / blockDim.x blocks, any blockDim.x

extern "C" __global__ void kernel_entry(float* likelihoods, const float* boxes, const float* scores, const int* labels, int num_boxes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_boxes) return;

    // Example log-likelihood calculation
    float x1 = boxes[idx * 4]; // OOB READ: change to boxes[idx * 4 - 1]
    float y1 = boxes[idx * 4 + 1];
    float x2 = boxes[idx * 4 + 2];
    float y2 = boxes[idx * 4 + 3];
    float width = x2 - x1;
    float height = y2 - y1;

    if (width <= 0 || height <= 0) {
        likelihoods[idx] = -__builtin_huge_valf();
        return;
    }

    // Simulate some likelihood calculation
    float likelihood = scores[idx] * (x2 - x1) * (y2 - y1);
    likelihoods[idx] = log(likelihood);
}
