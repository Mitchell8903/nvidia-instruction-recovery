// task: Calculate IoU between anchor boxes and ground truth boxes (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* anchors, // (gridSizeX * gridSizeY * numAnchors) - anchor boxes coordinates
    const float* gt_boxes, // (gridSizeX * gridSizeY * numGTBoxes) - ground truth box coordinates
    float* iou_results,   // (gridSizeX * gridSizeY * numAnchors * numGTBoxes) - output IoU results
    int numAnchors,
    int numGTBoxes,
    int gridSizeX,
    int gridSizeY) {
    
    const int anchorIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (anchorIndex >= numAnchors * gridSizeX * gridSizeY) return;

    const int gridIndex = anchorIndex / numAnchors;
    const int boxIndex = anchorIndex % numAnchors;

    float iou = 0.0f;
    for (int gtIndex = 0; gtIndex < numGTBoxes; ++gtIndex) {
        // Calculate IoU
        float i = max(anchors[anchorIndex * 4] - anchors[anchorIndex * 4 + 2], 0.0f);
        float j = max(anchors[anchorIndex * 4 + 3] - anchors[anchorIndex * 4 + 1], 0.0f);
        float k = max(gt_boxes[gtIndex * 4] - gt_boxes[gtIndex * 4 + 2], 0.0f);
        float l = max(gt_boxes[gtIndex * 4 + 3] - gt_boxes[gtIndex * 4 + 1], 0.0f);

        float intersection = i * j;
        float union_area = (i + k) * (j + l) - intersection;

        if (union_area > 0.0f) {
            iou = intersection / union_area;
        }

        // Inject WAW race by removing atomic operation
        iou_results[anchorIndex * numGTBoxes + gtIndex] = iou; // Original: atomicAdd(&iou_results[anchorIndex * numGTBoxes + gtIndex], iou);
    }
}
