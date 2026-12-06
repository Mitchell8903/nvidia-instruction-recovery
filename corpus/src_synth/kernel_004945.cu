// task: BVH traversal for self-intersection check (find any overlapping pair)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   node_data: [node_data[i] contains bounds for node i]
//        num_nodes: [number of nodes in the BVH]
// bounds: node_data is a valid pointer, num_nodes > 0
// launch: gridDim.x * blockDim.x >= num_nodes

extern "C" __global__ void kernel_entry(float* node_data, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float4 bounds_min = reinterpret_cast<float4*>(&node_data[idx * 8])[0];
    float4 bounds_max = reinterpret_cast<float4*>(&node_data[idx * 8])[1];

    for (long long j = idx; j <= num_nodes; ++j) { // Out-of-bounds read introduced here
        float4 other_bounds_min = reinterpret_cast<float4*>(&node_data[j * 8])[0];
        float4 other_bounds_max = reinterpret_cast<float4*>(&node_data[j * 8])[1];

        if (!(bounds_max.x < other_bounds_min.x || bounds_min.x > other_bounds_max.x ||
              bounds_max.y < other_bounds_min.y || bounds_min.y > other_bounds_max.y ||
              bounds_max.z < other_bounds_min.z || bounds_min.z > other_bounds_max.z)) {
            // Overlapping pair found
            // Implement handling here, e.g., atomic increment or early exit
            __threadfence();
            break; // Exit thread after finding an overlap for safety
        }
    }

    __syncthreads(); // Ensure all threads are done before exiting
}
