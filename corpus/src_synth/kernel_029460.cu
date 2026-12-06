// task: Compute geometric error for a simplified mesh patch (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input vertex positions (float4)
// bounds: vertices must be allocated and filled with valid float4 data
// launch: gridDim.x * blockDim.x = number of vertices, no need to check for block size overflow

__device__ float compute_distance(float4 a, float4 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* errors, const float4* vertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float4 vertex = vertices[idx]; // Out-of-bounds read: use idx instead of idx + 1
    float error = compute_distance(vertex, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    errors[idx] = error;
}
