// task: Interpolate 2D float LUT using bilinear interpolation
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   lut: 2D lookup table with float values, dims: dimensions of LUT (width, height), coords: input coordinates, result: output interpolated value
// bounds: lut is at least (2x2) in size, coords are in the range [0, dims[0)-1] and [0, dims[1)-1]
// launch: 1D grid-stride loop over all coordinates

__device__ float interpolate(float* lut, int2 dims, float2 coords) {
    int x = __float2int_rn(coords.x);
    int y = __float2int_rn(coords.y);
    float u = coords.x - x;
    float v = coords.y - y;

    if (x < 0 || x >= dims.x - 1 || y < 0 || y >= dims.y - 1) {
        return 0.0f; // Clamp out of bounds access
    }

    int index = (y * dims.x + x) * 4;
    float q11 = lut[index];
    float q12 = lut[index + 1];
    float q21 = lut[index + dims.x * 4];
    float q22 = lut[index + dims.x * 4 + 1];

    return q11 * (1 - u) * (1 - v) +
           q12 * u * (1 - v) +
           q21 * (1 - u) * v +
           q22 * u * v;
}

extern "C" __global__ void kernel_entry(float* lut, int2 dims, float2* coords, float* result, int num_coords) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_coords) {
        float temp = interpolate(lut, dims, coords[idx]);
        result[idx] = temp; // Swap the order of read and write
    }
}
