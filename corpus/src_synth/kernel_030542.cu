// task: CEM update fields based on conductivity (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* conductivity, float* electric_field, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    float conductance = conductivity[idx];
    if (conductance <= 0.0f) {
        electric_field[idx] = 0.0f;
    } else {
        float field_value = electric_field[idx];
        if (field_value > 1.0f) {
            electric_field[idx] = 1.0f;
        } else if (field_value < -1.0f) {
            electric_field[idx] = -1.0f;
        }
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
