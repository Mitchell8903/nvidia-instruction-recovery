// task: Trace paths for gradient domain path tracing (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float trace_path(const float* positions, const float* normals, int num_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return 0.0f;

    float result = 0.0f;
    for (int i = 0; i < 16; ++i) { // Grid-stride loop for 16 samples per thread
        int pos_idx = idx * 3 + i % 3;
        int norm_idx = idx * 3 + (i / 3 + 1) % 3;

        float x = positions[pos_idx];
        float y = positions[pos_idx + 1];
        float z = positions[pos_idx + 2];

        float nx = normals[norm_idx];
        float ny = normals[norm_idx + 1];
        float nz = normals[norm_idx + 2];

        // Simple path tracing logic
        result += x * y * z + nx * ny * nz;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* result, const float* positions, const float* normals, int num_samples) {
    *result = trace_path(positions, normals, num_samples);
}
