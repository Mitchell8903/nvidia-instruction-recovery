// task: Compare predicted labels to ground truth for a batch (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pred_labels [predicted labels], gt_labels [ground truth labels]
// bounds: pred_labels and gt_labels are of equal length
// launch: grid-stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(int* pred_labels, int* gt_labels, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        if (pred_labels[idx] != gt_labels[idx]) {
            pred_labels[idx] = -1; // WAW race: multiple threads can write to the same index
        }
    }
}
