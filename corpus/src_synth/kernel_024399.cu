// task: Trilinear 3D volume interpolation for signed 32-bit fixed-point (s16.16 format)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: Pointer to the input 3D volume, shape [W*H*D], type short
// bounds: W: width, H: height, D: depth of the volume
// launch: grid size (1, 1, 1), block size (1, 1, 1)
extern "C" __global__ void kernel_entry(short* data, int W, int H, int D) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= W || y >= H || z >= D) return;

    const float xf = static_cast<float>(x);
    const float yf = static_cast<float>(y);
    const float zf = static_cast<float>(z);

    const int xi = static_cast<int>(xf);
    const int yi = static_cast<int>(yf);
    const int zi = static_cast<int>(zf);

    const float xf_frac = xf - xi;
    const float yf_frac = yf - yi;
    const float zf_frac = zf - zi;

    short v000 = data[(zi * H + yi) * W + xi];
    short v100 = data[(zi * H + yi) * W + (xi + 1)];
    short v010 = data[((zi * H) + (yi + 1)) * W + xi];
    short v110 = data[((zi * H) + (yi + 1)) * W + (xi + 1)];

    short v001 = data[(zi + 1) * H * W + yi * W + xi];
    short v101 = data[(zi + 1) * H * W + yi * W + (xi + 1)];
    short v011 = data[(zi + 1) * H * W + (yi + 1) * W + xi];
    short v111 = data[(zi + 1) * H * W + (yi + 1) * W + (xi + 1)];

    const float v00_interpolated = (1.0f - xf_frac) * v000 + xf_frac * v100;
    const float v10_interpolated = (1.0f - xf_frac) * v010 + xf_frac * v110;
    const float v01_interpolated = (1.0f - xf_frac) * v001 + xf_frac * v101;
    const float v11_interpolated = (1.0f - xf_frac) * v011 + xf_frac * v111;

    const float value = (1.0f - yf_frac) * v00_interpolated + yf_frac * v10_interpolated;
    const float result = (1.0f - zf_frac) * value + zf_frac * ((1.0f - yf_frac) * v01_interpolated + yf_frac * v11_interpolated);

    // Output the interpolated value
    data[(z * H + y) * W + x] = static_cast<short>(result); // Removed if (threadIdx.x == 0) guard and replaced atomicAdd with plain write
}
