// task: Calculate IoU between predicted boxes and ground truth boxes (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pred_boxes: pointer to array of predicted bounding boxes [x1, y1, x2, y2]
//         gt_boxes:   pointer to array of ground truth bounding boxes [x1, y1, x2, y2]
//         scores:     pointer to array of confidence scores for each prediction
//         iou_out:    pointer to output array where IoU results will be stored
// bounds: pred_boxes and gt_boxes are aligned by batch index, both have shape (batch_size, 4)
// launch: gridDim.x = number of batches, blockDim.x = number of boxes per batch

__device__ float iou(float* pred_box, float* gt_box) {
    float pred_x1 = pred_box[0];
    float pred_y1 = pred_box[1];
    float pred_x2 = pred_box[2];
    float pred_y2 = pred_box[3];

    float gt_x1 = gt_box[0];
    float gt_y1 = gt_box[1];
    float gt_x2 = gt_box[2];
    float gt_y2 = gt_box[3];

    float inter_x1 = max(pred_x1, gt_x1);
    float inter_y1 = max(pred_y1, gt_y1);
    float inter_x2 = min(pred_x2, gt_x2);
    float inter_y2 = min(pred_y2, gt_y2);

    float inter_area = max(inter_x2 - inter_x1, 0.0f) * max(inter_y2 - inter_y1, 0.0f);
    float pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1);
    float gt_area = (gt_x2 - gt_x1) * (gt_y2 - gt_y1);

    return inter_area / (pred_area + gt_area - inter_area);
}

extern "C" __global__ void kernel_entry(float* pred_boxes, float* gt_boxes, float* scores, float* iou_out) {
    long long batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= blockDim.x * gridDim.x) return;

    float* pred_box = pred_boxes + batch_idx * 4;
    float* gt_box = gt_boxes + batch_idx * 4;

    float iou_val = iou(pred_box, gt_box);
    // Remove the __syncthreads()
    // __syncthreads();
    iou_out[batch_idx] = iou_val;
}
