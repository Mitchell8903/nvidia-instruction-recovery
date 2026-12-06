// task: Interpolate SPH particle scalar field to a grid (float, generic field).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input SPH particle data with positions and values
// bounds: data is allocated for num_particles elements
// launch: 1D block and grid size based on num_particles
extern "C" __global__ void kernel_entry(float* output, const float* data, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = data[idx * 4]; // position x
    float y = data[idx * 4 + 1]; // position y
    float z = data[idx * 4 + 2]; // position z
    float value = data[idx * 4 + 3]; // scalar field value

    const int grid_size = 64; // Example grid size, adjust as needed
    float grid_res = 1.0f / (grid_size - 1);
    int gx = static_cast<int>(x / grid_res);
    int gy = static_cast<int>(y / grid_res);
    int gz = static_cast<int>(z / grid_res);

    // Bounds check
    if (gx < 0 || gx >= grid_size || gy < 0 || gy >= grid_size || gz < 0 || gz >= grid_size) return;

    float wx = x - gx * grid_res;
    float wy = y - gy * grid_res;
    float wz = z - gz * grid_res;

    // Bilinear interpolation in each dimension
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 2; ++k) {
                int nx = gx + i;
                int ny = gy + j;
                int nz = gz + k;

                // Bounds check
                if (nx >= grid_size || ny >= grid_size || nz >= grid_size) continue;

                float weight = ((1 - wx) * (1 - wy) * (1 - wz)) *
                               (data[(nx * grid_size + ny) * grid_size + nz] *
                                data[((nx + 1) * grid_size + ny) * grid_size + nz] *
                                data[(nx * grid_size + (ny + 1)) * grid_size + nz] *
                                data[((nx + 1) * grid_size + (ny + 1)) * grid_size + nz]);
                atomicAdd(&output[gx * grid_size + gy], weight);
            }
        }
    }
}
