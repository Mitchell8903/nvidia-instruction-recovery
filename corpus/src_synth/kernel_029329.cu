// task: Translate float3 vertices in-place by a float3 vector
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: pointer to an array of float3 vertices
// bounds: vertices is not NULL, num_vertices > 0
// launch: grid-stride loop, num_vertices is a positive integer

__device__ void addFloat3(float* v1, const float* v2) {
    v1[0] += v2[0];
    v1[1] += v2[1];
    v1[2] += v2[2];
}

extern "C" __global__ void kernel_entry(float* vertices, const float* translation, int num_vertices) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(num_vertices)) { // OOB read vulnerability
        addFloat3(&vertices[index * 3], translation);
    }
}
