// task: Filter points by intensity threshold (float, output new point cloud)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_points - float pointer to input point cloud
// bounds: input_points is a valid pointer, num_points > 0
// launch: grid-stride loop required for varying block sizes and grids

__device__ void filter_point(const float* input_points, int idx, float threshold, float* output_points) {
    if (input_points[idx] >= threshold) {
        output_points[idx * 4] = input_points[idx]; // Removed atomicAdd to introduce WAW race
    }
}

extern "C" __global__ void kernel_entry(const float* input_points, float threshold, float* output_points, int num_points) {
    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int idx = thread_idx + block_idx * stride; idx < num_points; idx += stride) {
        filter_point(input_points, idx, threshold, output_points);
    }
}
