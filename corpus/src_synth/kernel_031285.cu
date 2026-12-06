// task: Update fluid saturations based on explicit flux terms (float, per cell)
// injection_type: oob_write

// args:   s_in: input saturation array, s_out: output saturation array, f_in: flux array
// bounds: s_in, s_out, and f_in arrays are of size nx * ny
// launch: (nx + 255) / 256, (ny + 255) / 256

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* s_in, float* s_out, const float* f_in, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    const int linear_idx = idx + idy * nx;
    float s = s_in[linear_idx];
    float f = f_in[linear_idx];

    // Update saturation based on flux term
    float new_s = s - f * 0.1f; // Simplified example

    // Clamp the saturation to be within [0, 1]
    new_s = clamp(new_s, 0.0f, 1.0f);

    s_out[linear_idx + 1] = new_s; // Out-of-bounds write
}
