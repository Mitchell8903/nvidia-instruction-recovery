// task: Validate an edge for flipping using point coordinates from texture memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* edge_points, float flip_threshold) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Accessing point coordinates
    float x = edge_points[index].x;
    float y = edge_points[index].y;

    // Example condition to decide flipping based on some criteria (e.g., distance from origin)
    bool flip_condition = x * x + y * y > flip_threshold * flip_threshold;

    // Shared memory to store the decision
    __shared__ bool shared_flip[256];
    shared_flip[threadIdx.x] = flip_condition;
    __syncthreads();

    // Reduction to find any flip condition
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_flip[threadIdx.x] |= shared_flip[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        edge_points[index].w = static_cast<float>(shared_flip[0]);
    }
}
