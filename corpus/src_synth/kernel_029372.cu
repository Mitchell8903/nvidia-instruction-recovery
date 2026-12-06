// task: Compute per-vertex texture coordinate distortion (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateDistortion(float u, float v) {
    // Example distortion function: simple quadratic distortion
    return u * u + v * v;
}

extern "C" __global__ void kernel_entry(char* out, const char* in_vertices, const char* in_uvs, int vertex_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vertex_count) return;

    float u = *reinterpret_cast<const float*>(in_uvs + 4 * idx);
    float v = *reinterpret_cast<const float*>(in_uvs + 4 * idx + 4);

    float distortion = calculateDistortion(u, v);

    *reinterpret_cast<float*>(out + 4 * (idx + 1)) = distortion; // Out-of-bounds write
}
