// task: Anchor box assignment to ground truth (using max IoU) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   boxes:      [N, 4] float - anchor boxes
//        gt_boxes:   [M, 4] float - ground truth boxes
//        ious:       [N, M] float - output IoU matrix
// bounds: N > 0, M > 0
// launch: grid-stride loop over N * M

extern "C" __global__ void kernel_entry(
    const float* boxes,
    const float* gt_boxes,
    float* ious,
    int N,
    int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        int box_idx = idx / M;
        int gt_box_idx = idx % M;

        float box_x1 = boxes[box_idx * 4];
        float box_y1 = boxes[box_idx * 4 + 1];
        float box_x2 = boxes[box_idx * 4 + 2];
        float box_y2 = boxes[box_idx * 4 + 3];

        float gt_box_x1 = gt_boxes[gt_box_idx * 4];
        float gt_box_y1 = gt_boxes[gt_box_idx * 4 + 1];
        float gt_box_x2 = gt_boxes[gt_box_idx * 4 + 2];
        float gt_box_y2 = gt_boxes[gt_box_idx * 4 + 3];

        if (threadIdx.x < M) { // Introduce divergence
            __syncthreads();
        }

        float overlap_w = max(0.0f, min(box_x2, gt_box_x2) - max(box_x1, gt_box_x1));
        float overlap_h = max(0.0f, min(box_y2, gt_box_y2) - max(box_y1, gt_box_y1));

        float intersection = overlap_w * overlap_h;
        float box_area = (box_x2 - box_x1) * (box_y2 - box_y1);
        float gt_box_area = (gt_box_x2 - gt_box_x1) * (gt_box_y2 - gt_box_y1);

        ious[idx] = intersection / (box_area + gt_box_area - intersection);
    }
}
