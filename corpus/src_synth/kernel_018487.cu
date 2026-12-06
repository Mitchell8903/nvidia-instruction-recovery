// task: Compute bounding box area (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   boxes: pointer to array of float[4] representing [x1, y1, x2, y2]
// bounds: boxes[i][j] is a valid float for all i, j such that 0 <= i < num_boxes and 0 <= j < 4
// launch: num_boxes > 0

__device__ float compute_area(float* box) {
    return (box[2] - box[0]) * (box[3] - box[1]);
}

extern "C" __global__ void kernel_entry(float* boxes, float* areas, int num_boxes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_boxes) {
        float area = compute_area(&boxes[idx * 4]);
        // Introduce a RAW race here by removing the __syncthreads()
        areas[idx] = area; // Read before write, race condition
    }
}
