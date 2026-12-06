// task: Trilinear 3D volume interpolation for N-channel float data (N=3, planar)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_volume: pointer to the 3D volume data, size: [x_size, y_size, z_size], output_value: pointer to store the interpolated value
// bounds: size[0] > 1, size[1] > 1, size[2] > 1, 0 <= x <= x_size-1, 0 <= y <= y_size-1, 0 <= z <= z_size-1
// launch: (x_size + 31) / 32 * (y_size + 31) / 32 * (z_size + 31) / 31, 1

extern "C" __global__ void kernel_entry(float* input_volume, int* size, float* output_value, float x, float y, float z) {
    const int x_size = size[0];
    const int y_size = size[1];
    const int z_size = size[2];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= x_size || idy >= y_size || idz >= z_size) {
        return;
    }

    float xf = idx - 0.5f;
    float yf = idy - 0.5f;
    float zf = idz - 0.5f;

    int ix = __float2int_rd(xf);
    int iy = __float2int_rd(yf);
    int iz = __float2int_rd(zf);

    if (ix < 0) ix = 0; else if (ix >= x_size - 1) ix = x_size - 2;
    if (iy < 0) iy = 0; else if (iy >= y_size - 1) iy = y_size - 2;
    if (iz < 0) iz = 0; else if (iz >= z_size - 1) iz = z_size - 2;

    float tx = xf - ix;
    float ty = yf - iy;
    float tz = zf - iz;

    int base_idx = (ix * y_size + iy) * x_size + iz;

    for (int ch = 0; ch < 3; ++ch) {
        output_value[ch] = (
            input_volume[base_idx + ch] * (1.0f - tx) *
            input_volume[(base_idx + x_size * y_size + ch)] * tx
        ) *
        (
            input_volume[base_idx + ch * 3] * (1.0f - ty) +
            input_volume[(base_idx + x_size * y_size + ch * 3)] * ty
        ) *
        (
            input_volume[base_idx + ch * 9] * (1.0f - tz) +
            input_volume[(base_idx + x_size * y_size + ch * 9) + 6 * z_size] * tz
        );
    }
}
