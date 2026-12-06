// task: Reconstruct charm quarks from D-meson decays (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_d_meson_positions: pointer to the positions of D-mesons
// bounds: input_d_meson_positions is allocated and contains valid data for the given grid size
// launch: 1D grid with block size matching the number of D-mesons

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* input_d_meson_positions, float* output_charm_quark_positions) {
    long long d_meson_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (d_meson_index >= gridDim.x * blockDim.x) return;

    // Assuming charm quarks are at the center of D-mesons
    float x = input_d_meson_positions[d_meson_index];
    float y = input_d_meson_positions[d_meson_index + gridDim.x * blockDim.x];
    float z = input_d_meson_positions[d_meson_index + 2 * gridDim.x * blockDim.x];

    output_charm_quark_positions[d_meson_index] = x;
    output_charm_quark_positions[d_meson_index + gridDim.x * blockDim.x] = y;
    output_charm_quark_positions[d_meson_index + 2 * gridDim.x * blockDim.x + 1] = z; // oob write
}
