// task: Find nearest neighbor agent using k-d tree (float, pre-built tree)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_query: float, *input_data: const float*, k: int, *output_indices: int*, *output_distances: float*
// bounds: gridDim.x * blockDim.x agents, each agent has access to the entire input data and output arrays
// launch: for each agent in grid, compute nearest neighbor using k-d tree

__device__ int compare(const float* a, const float* b, int dim) {
    return (a[dim] < b[dim]) ? -1 : ((a[dim] > b[dim]) ? 1 : 0);
}

extern "C" __global__ void kernel_entry(float d_query, const float* input_data, int k, int* output_indices, float* output_distances) {
    extern __shared__ float shared_buffer[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int dim = threadIdx.y;

    // Load data into shared memory
    if (dim < k) {
        shared_buffer[threadIdx.x * k + dim] = input_data[idx * k + dim];
    }
    __syncthreads();

    float min_distance = __FLT_MAX__;
    int min_index = -1;

    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i != idx) {
            float distance = 0.0f;
            for (int d = 0; d < k; ++d) {
                float diff = shared_buffer[i * k + d] - input_data[idx * k + d];
                distance += diff * diff;
            }
            if (distance < min_distance) {
                min_distance = distance;
                min_index = i;
            }
        }
    }

    // Store result in global memory
    output_indices[idx] = min_index;
    __syncthreads(); // Removed sync to introduce WAR race
    output_distances[idx] = min_distance;
}
