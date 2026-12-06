// task: Read triangle vertex data from global memory (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 read_vertex(int idx, const float* vertices) {
    long long i = static_cast<long long>(idx) * 3;
    return make_float3(vertices[i], vertices[i + 1], vertices[i + 2]);
}

extern "C" __global__ void kernel_entry(int num_vertices, const float* vertices, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vertices) {
        // Example operation: set output to the x-coordinate of the vertex
        output[idx] = read_vertex(idx, vertices).x;  // Removed __syncthreads()
    }
}
