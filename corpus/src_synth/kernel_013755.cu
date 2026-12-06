// task: Ultrasound shear wave elastography, float, displacement field estimation
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_displacement_field,
                                       const float* d_input_data,
                                       int width, int height, int depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    long long global_idx = static_cast<long long>(idx);
    int x = static_cast<int>(global_idx % width);
    int y = static_cast<int>((global_idx / width) % height);
    int z = static_cast<int>(global_idx / (width * height));

    float displacement = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        if (x + dx < 0 || x + dx >= width) continue;

        for (int dy = -1; dy <= 1; ++dy) {
            if (y + dy < 0 || y + dy >= height) continue;

            for (int dz = -1; dz <= 1; ++dz) {
                if (z + dz < 0 || z + dz >= depth) continue;

                long long neighbor_idx = global_idx + dx + width * (dy + height * dz);
                float neighbor_value = d_input_data[neighbor_idx];
                displacement += neighbor_value;
            }
        }
    }

    // Remove __syncthreads() to introduce a race condition
    d_displacement_field[idx] = displacement / 27.0f;
}
