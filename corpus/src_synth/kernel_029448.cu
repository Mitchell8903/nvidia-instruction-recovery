// task: Compute vertex attribute merge costs (e.g., color, UV) for simplification (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_attr1: input attributes 1, src_attr2: input attributes 2, dst_attr: output merged attributes, num_vertices: number of vertices
// bounds: src_attr1, src_attr2, and dst_attr must be valid pointers to arrays of at least 'num_vertices' elements. 'num_vertices' must be positive.
// launch: any positive grid/block size

__device__ float merge_attributes(float a, float b) {
    return (a + b) / 2.0f; // Simple average for demonstration
}

extern "C" __global__ void kernel_entry(const float* src_attr1, const float* src_attr2, float* dst_attr, int num_vertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_vertices)) return; // Bounds check
    
    __shared__ float shared_attr1[256];
    __shared__ float shared_attr2[256];
    
    int local_idx = threadIdx.x % 256;
    shared_attr1[local_idx] = src_attr1[idx];
    // Removed __syncthreads() here
    dst_attr[idx] = merge_attributes(shared_attr1[local_idx], shared_attr2[local_idx]);
}
