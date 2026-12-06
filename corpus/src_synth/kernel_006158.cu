// task: Detect overlaps between axis-aligned bounding boxes (AABBs) (float, one AABB pair per thread)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   box_min_x, box_max_x, box_min_y, box_max_y, box_min_z, box_max_z - float values representing the minimum and maximum coordinates of each AABB
// bounds: None
// launch: Grid-stride loop; block size must be 1x1x1 with grid size matching the number of AABB pairs

extern "C" __global__ void kernel_entry(float* box_min_x, float* box_max_x, float* box_min_y, float* box_max_y, float* box_min_z, float* box_max_z) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Early exit for out-of-bounds threads

    float min_x1 = box_min_x[idx];
    float max_x1 = box_max_x[idx];
    float min_y1 = box_min_y[idx];
    float max_y1 = box_max_y[idx];
    float min_z1 = box_min_z[idx];
    float max_z1 = box_max_z[idx];

    float min_x2, max_x2, min_y2, max_y2, min_z2, max_z2;
    int idx2 = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx2 >= gridDim.y * blockDim.y) return; // Early exit for out-of-bounds threads

    float* box_min_x_ptr = &box_min_x[idx2];
    float* box_max_x_ptr = &box_max_x[idx2];
    float* box_min_y_ptr = &box_min_y[idx2];
    float* box_max_y_ptr = &box_max_y[idx2];
    float* box_min_z_ptr = &box_min_z[idx2];
    float* box_max_z_ptr = &box_max_z[idx2];

    min_x2 = *box_min_x_ptr;
    max_x2 = *box_max_x_ptr;
    min_y2 = *box_min_y_ptr;
    max_y2 = *box_max_y_ptr;
    min_z2 = *box_min_z_ptr;
    max_z2 = *box_max_z_ptr;

    // Check for overlap
    bool overlaps = (min_x1 <= max_x2 && max_x1 >= min_x2) &&
                    (min_y1 <= max_y2 && max_y1 >= min_y2) &&
                    (min_z1 <= max_z2 && max_z1 >= min_z2);

    // Output result (for verification purposes)
    float* overlap_result = (float*)((char*)box_min_x + idx * sizeof(float));
    *overlap_result = overlaps ? 1.0f : 0.0f;
}
