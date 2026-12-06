// task: Filter bounding boxes by class label (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   boxes: pointer to bounding box data, class_labels: pointer to class label data, output_indices: pointer to output indices, num_boxes: number of bounding boxes
// bounds: boxes and class_labels are at least num_boxes elements long. output_indices has enough space for all boxes with label 1
// launch: gridsize = (num_boxes + blocksize - 1) / blocksize

__device__ __forceinline__ bool is_class_1(int label) {
    return label == 1;
}

extern "C" __global__ void kernel_entry(int* boxes, int* class_labels, int* output_indices, int num_boxes) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_boxes) {
        if (is_class_1(class_labels[idx])) {
            output_indices[blockIdx.x] = static_cast<int>(idx);
        }
    }
}
