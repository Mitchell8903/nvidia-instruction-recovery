// task: CEM update material properties based on field strength (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* field_strengths, int nx, int ny, float* material_properties
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ float clamp(float value, float min_val, float max_val) {
    return (value < min_val) ? min_val : ((value > max_val) ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* field_strengths, int nx, int ny, float* material_properties) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < ny; ++j) {
        long long linear_idx = j * nx + idx;
        float fs = field_strengths[linear_idx];
        float new_mp = clamp(fs * 1.5f, 0.0f, 100.0f); // Example update logic
        material_properties[linear_idx] = new_mp; // Removed if (threadIdx.x == 0) guard
    }
}
