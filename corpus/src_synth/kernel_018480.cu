// task: Non-Maximum Suppression (NMS) candidate filtering (float, per class)
// injection_type: war_data_race

// args:   in_data(float*): input data array
// bounds: in_data is a 2D array with dimensions (num_classes, num_boxes)
// launch: gridDim.x = ceil(num_classes / blockDim.x), blockDim.x = max(1, num_classes)

extern "C" __global__ void kernel_entry(float* in_data) {
    const int class_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (class_idx >= gridDim.x * blockDim.x) return;

    const int num_boxes = 4; // Assuming each box has 4 coordinates
    for (int i = 0; i < num_boxes; ++i) {
        float* box_i = in_data + class_idx * num_boxes + i;
        if (box_i[0] == -1.0f) continue; // Skip invalid boxes

        for (int j = i + 1; j < num_boxes; ++j) {
            float* box_j = in_data + class_idx * num_boxes + j;
            if (box_j[0] == -1.0f) continue; // Skip invalid boxes

            float x_min = fminf(box_i[0], box_j[0]);
            float y_min = fminf(box_i[1], box_j[1]);
            float x_max = fmaxf(box_i[2], box_j[2]);
            float y_max = fmaxf(box_i[3], box_j[3]);

            float intersection_width = fmaxf(0.0f, x_max - x_min);
            float intersection_height = fmaxf(0.0f, y_max - y_min);
            float intersection_area = intersection_width * intersection_height;

            float area_box_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1]);
            float area_box_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1]);
            float iou = intersection_area / (area_box_i + area_box_j - intersection_area);

            if (iou > 0.5f) { // NMS threshold
                box_j[0] = -1.0f; // Mark as suppressed
            }
        }
    }
}
