// task: Optimize container loading (int, 3D bin packing heuristic, shared memory).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* boxes, int* bins, int num_boxes, int num_bins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_boxes) return;

    int best_bin = -1;
    for (int bin_idx = 0; bin_idx <= num_bins; ++bin_idx) { // Shift upper-bound by +1
        // Bounds check
        if (bin_idx < 0 || bin_idx >= num_bins) continue;

        // Shared memory for bin dimensions
        __shared__ int shared_bin[3];
        if (threadIdx.x == 0) {
            shared_bin[0] = bins[bin_idx * 3 + 0]; // width
            shared_bin[1] = bins[bin_idx * 3 + 1]; // height
            shared_bin[2] = bins[bin_idx * 3 + 2]; // depth
        }
        __syncthreads();

        int box_width = boxes[idx * 3 + 0];
        int box_height = boxes[idx * 3 + 1];
        int box_depth = boxes[idx * 3 + 2];

        // Check if the box fits in the bin
        if (box_width <= shared_bin[0] && box_height <= shared_bin[1] && box_depth <= shared_bin[2]) {
            best_bin = bin_idx;
            break; // No need to check further bins for this box
        }
    }

    // Write the result back to global memory
    if (best_bin != -1) {
        boxes[idx * 3 + 3] = best_bin; // Store the best bin index
    } else {
        boxes[idx * 3 + 3] = -1; // No valid bin found
    }
}
