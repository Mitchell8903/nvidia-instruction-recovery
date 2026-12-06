// task: Cooperative group NMS box comparison (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* boxes, float* scores, float* suppressed, int num_boxes, float iou_threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_boxes) return;

    suppressed[idx] = 0; // WAW race introduced here
    for (int j = idx + 1; j < num_boxes; ++j) {
        // Bounds checks
        const float* box1 = boxes + idx * 4;
        const float* box2 = boxes + j * 4;
        if (box1[0] >= box2[2] || box1[2] <= box2[0] || box1[1] >= box2[3] || box1[3] <= box2[1]) {
            continue;
        }

        // Compute IoU
        float inter_x1 = max(box1[0], box2[0]);
        float inter_y1 = max(box1[1], box2[1]);
        float inter_x2 = min(box1[2], box2[2]);
        float inter_y2 = min(box1[3], box2[3]);
        float inter_area = max(inter_x2 - inter_x1, 0.0f) * max(inter_y2 - inter_y1, 0.0f);

        float box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1]);
        float box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1]);
        float iou = inter_area / (box1_area + box2_area - inter_area);

        if (iou > iou_threshold) {
            suppressed[j] = 1; // WAW race introduced here
        }
    }
}
