// task: K-Means: Calculate centroid of bounding boxes for 3D objects
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_boxes: pointer to input bounding boxes (4D float), num_boxes: number of boxes, centroids: output centroids (3D float)
// bounds: num_boxes > 0, each box has 8 vertices
// launch: grid-stride loop over boxes

extern "C" __global__ void kernel_entry(float* in_boxes, int num_boxes, float* centroids) {
    const long long box_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (box_idx >= num_boxes) return;

    __shared__ float centroid[3];
    if (threadIdx.x == 0) centroid[0] = 0.0f; centroid[1] = 0.0f; centroid[2] = 0.0f;
    // Removed the first __syncthreads()

    const long long vertex_offset = box_idx * 8 * 3;
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;

    for (int v = threadIdx.x; v < 24; v += blockDim.x) {
        if (v < 8) {
            const long long idx = vertex_offset + v * 3;
            sum_x += in_boxes[idx];
            sum_y += in_boxes[idx + 1];
            sum_z += in_boxes[idx + 2];
        }
    }

    // Removed the second __syncthreads()

    if (threadIdx.x == 0) {
        centroid[0] = sum_x / 8.0f;
        centroid[1] = sum_y / 8.0f;
        centroid[2] = sum_z / 8.0f;
    }
    // Removed the third __syncthreads()

    if (threadIdx.x == 0) {
        centroids[blockIdx.x * 3] = centroid[0];
        centroids[blockIdx.x * 3 + 1] = centroid[1];
        centroids[blockIdx.x * 3 + 2] = centroid[2];
    }
}
