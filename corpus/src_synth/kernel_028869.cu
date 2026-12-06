// task: Calculate 2D centroid of polygon (float, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* coords - input coordinates, [x1, y1, x2, y2, ..., xn, yn], float* centroids - output centroids, [cx1, cy1, cx2, cy2, ..., cxn, cym]
// bounds: coords is always a multiple of 4 floats, centroids must have the same size as coords
// launch: blockIdx.x corresponds to each coordinate set in the batch

__device__ float compute_centroid_x(float x1, float y1, float x2, float y2) {
    return (x1 + x2) * 0.5f;
}

__device__ float compute_centroid_y(float y1, float y2) {
    return (y1 + y2) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* coords, float* centroids, int n_coords_per_set) {
    // Bounds check
    if (threadIdx.x >= n_coords_per_set / 4) {
        return;
    }

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load coordinates
    float x1 = coords[4 * idx];
    float y1 = coords[4 * idx + 1];
    float x2 = coords[4 * idx + 2];
    float y2 = coords[4 * idx + 3];

    __syncthreads(); // Move syncthreads here to introduce the race

    // Compute centroid
    float cx = compute_centroid_x(x1, y1, x2, y2);
    float cy = compute_centroid_y(y1, y2);

    // Store centroid
    centroids[4 * idx] = cx;
    centroids[4 * idx + 1] = cy;
}
