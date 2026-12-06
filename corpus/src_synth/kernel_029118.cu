// task: Compute scalar field values for points using radial basis functions (float, shared memory for RBF centers)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float rbf_kernel(float distance, float sigma) {
    return exp(-distance / (2.0 * sigma * sigma));
}

extern "C" __global__ void kernel_entry(float *output, const float *input_points, const float *rbf_centers, const float *rbf_weights, int num_points, int num_centers) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    float result = 0.0f;
    __shared__ float shared_rbf_centers[256];
    shared_rbf_centers[threadIdx.x] = rbf_centers[threadIdx.x];
    __syncthreads();

    for (int center_idx = 0; center_idx < num_centers; ++center_idx) {
        float distance_x = input_points[point_idx * 3 + 0] - shared_rbf_centers[center_idx * 3 + 0];
        float distance_y = input_points[point_idx * 3 + 1] - shared_rbf_centers[center_idx * 3 + 1];
        float distance_z = input_points[point_idx * 3 + 2] - shared_rbf_centers[center_idx * 3 + 2];
        float distance = sqrt(distance_x * distance_x + distance_y * distance_y + distance_z * distance_z);
        result += rbf_weights[center_idx] * rbf_kernel(distance, /*sigma*/ 1.0f);
    }

    output[point_idx] = result; // Out-of-bounds write: should be output[point_idx]
}
