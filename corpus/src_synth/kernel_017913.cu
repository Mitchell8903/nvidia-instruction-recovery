// task: Compute 2D grid traversability from varying ground materials (int8 to float, lookup).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ ground_materials,
    const int16_t* __restrict__ material_codes,
    const float* __restrict__ traversability_map,
    float* __restrict__ output_traversability,
    const int width, const int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        int8_t material = ground_materials[idx];
        float traversability = 0.0f;

        for (int i = 0; i <= material_codes[material]; ++i) { // Change from < to <=
            traversability += traversability_map[i]; // No change needed here
        }

        output_traversability[idx] = traversability / material_codes[material];
    }
}
