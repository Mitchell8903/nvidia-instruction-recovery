// task: Nearest neighbor 3D volume interpolation (half)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float interpolate(float* data, int3 dims, float x, float y, float z) {
    // Bounds check for grid-stride loop
    int xi = min(max(int(x), 0), dims.x - 1);
    int yi = min(max(int(y), 0), dims.y - 1);
    int zi = min(max(int(z), 0), dims.z - 1);

    // Interpolate in x dimension
    float xfrac = x - xi;
    float v0 = data[zi * dims.x * dims.y + yi * dims.x + xi]; // Original line
    float v1 = data[zi * dims.x * dims.y + yi * dims.x + (xi + 1)]; // Original line
    float val_x = v0 + xfrac * (v1 - v0); // Original line

    // Interpolate in y dimension
    float yfrac = y - yi;
    v0 = val_x; // Original line
    v1 = data[zi * dims.x * dims.y + (yi + 1) * dims.x + xi]; // Original line
    float val_xy = v0 + yfrac * (v1 - v0); // Original line

    // Interpolate in z dimension
    float zfrac = z - zi;
    v0 = val_xy; // Original line
    v1 = data[(zi + 1) * dims.x * dims.y + yi * dims.x + xi]; // Original line
    return v0 + zfrac * (v1 - v0); // Original line
}

extern "C" __global__ void kernel_entry(float* input, float* output, int3 input_dims, float scale_x, float scale_y, float scale_z) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_dims.x * input_dims.y * input_dims.z) return;

    // Calculate scaled coordinates
    float x_scaled = index % input_dims.x * scale_x; // Original line
    float y_scaled = (index / input_dims.x) % input_dims.y * scale_y; // Original line
    float z_scaled = (index / (input_dims.x * input_dims.y)) * scale_z; // Original line

    // Interpolate and store result
    output[index] = interpolate(input, input_dims, x_scaled, y_scaled, z_scaled); // Original line
}
