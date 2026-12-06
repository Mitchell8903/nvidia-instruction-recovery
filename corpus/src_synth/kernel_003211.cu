// task: Query K-D tree for photon density estimation using texture fetches (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query_points - float* pointer to array of query points
// bounds: query_points is at least [gridDim.x * blockDim.x] elements
// launch: gridDim.x * blockDim.x >= number_of_query_points

__device__ float query_kdtree(const float* __restrict__ kdtree, const int* __restrict__ indices, int node_id, const float3& query) {
    if (node_id < 0) return -1.0f; // Base case: no valid node found

    int node_index = node_id * 6;
    float node_value = *(kdtree + node_index + 3); // Node value is the split dimension value
    bool left_node = query.x <= node_value;

    if (left_node) {
        return query_kdtree(kdtree, indices, *(indices + node_index), query);
    } else {
        return query_kdtree(kdtree, indices, *(indices + node_index + 1), query);
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* kdtree, const int* indices, const float3* query_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 query_point = *(query_points + idx);
    float density = query_kdtree(kdtree, indices, 0, query_point);

    if (density != -1.0f) {
        output[idx] = density;
    } else {
        output[idx] = 0.0f; // Default value if no valid node found
    }

    __syncthreads(); // Introduce barrier divergence by moving it inside a conditional block
}
