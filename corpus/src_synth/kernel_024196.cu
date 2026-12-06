// task: Nearest neighbor 3D volume interpolation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_volume: float* - pointer to the input 3D volume data
// bounds: input_volume is a valid 3D array with dimensions width x height x depth
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y, gridDim.z = depth / blockDim.z

__device__ float linear_interpolate(float v0, float v1, float t) {
    return v0 + (v1 - v0) * t;
}

extern "C" __global__ void kernel_entry(float* input_volume, float* output_volume, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float v000, v100, v010, v110, v001, v101, v011, v111;
    int x0 = max(0, min(x - 1, width - 1));
    int y0 = max(0, min(y - 1, height - 1));
    int z0 = max(0, min(z - 1, depth - 1));
    int x1 = max(0, min(x + 1, width - 1)); // Out-of-bounds read introduced here
    int y1 = max(0, min(y, height - 1));
    int z1 = max(0, min(z, depth - 1));

    v000 = input_volume[z0 * (width * height) + y0 * width + x0];
    v100 = input_volume[z0 * (width * height) + y0 * width + x1]; // Out-of-bounds read
    v010 = input_volume[z0 * (width * height) + y1 * width + x0];
    v110 = input_volume[z0 * (width * height) + y1 * width + x1]; // Out-of-bounds read
    v001 = input_volume[z1 * (width * height) + y0 * width + x0];
    v101 = input_volume[z1 * (width * height) + y0 * width + x1]; // Out-of-bounds read
    v011 = input_volume[z1 * (width * height) + y1 * width + x0];
    v111 = input_volume[z1 * (width * height) + y1 * width + x1]; // Out-of-bounds read

    float tx = x - x0, ty = y - y0, tz = z - z0;

    float a = linear_interpolate(linear_interpolate(v000, v100, tx), linear_interpolate(v010, v110, tx), ty);
    float b = linear_interpolate(linear_interpolate(v001, v101, tx), linear_interpolate(v011, v111, tx), ty);
    float output_value = linear_interpolate(a, b, tz);

    output_volume[z * (width * height) + y * width + x] = output_value;
}
