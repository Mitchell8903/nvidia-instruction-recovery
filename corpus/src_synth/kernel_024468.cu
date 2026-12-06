// task: Trilinear 3D volume interpolation with a fixed-point fractional part (e.g., 16.16 fixed point)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input volume data, out: output volume data, x: fractional X coordinates, y: fractional Y coordinates, z: fractional Z coordinates, w: width of the input volume, h: height of the input volume, d: depth of the input volume
// bounds: 0 <= x < w, 0 <= y < h, 0 <= z < d
// launch: grid-stride loop over output volume elements

extern "C" __global__ void kernel_entry(float* in, float* out, short* x, short* y, short* z, int w, int h, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / (h * d);
    int j = (idx / d) % h;
    int k = idx % d;

    float fx = x[idx] / 256.0f; // convert fixed-point to float
    float fy = y[idx] / 256.0f;
    float fz = z[idx] / 256.0f;

    int ix = (int)fx;
    int iy = (int)fy;
    int iz = (int)fz;

    float wx = fx - ix;
    float wy = fy - iy;
    float wz = fz - iz;

    if (ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1 && iz >= 0 && iz < d - 1) {
        out[idx] = (
            in[(iz + 0) * w * h + (iy + 0) * w + ix] * (1.0f - wx) * (1.0f - wy) * (1.0f - wz) +
            in[(iz + 0) * w * h + (iy + 0) * w + ix + 1] * wx * (1.0f - wy) * (1.0f - wz) +
            in[(iz + 0) * w * h + (iy + 1) * w + ix] * (1.0f - wx) * wy * (1.0f - wz) +
            in[(iz + 0) * w * h + (iy + 1) * w + ix + 1] * wx * wy * (1.0f - wz) +
            in[(iz + 1) * w * h + (iy + 0) * w + ix] * (1.0f - wx) * (1.0f - wy) * wz +
            in[(iz + 1) * w * h + (iy + 0) * w + ix + 1] * wx * (1.0f - wy) * wz +
            in[(iz + 1) * w * h + (iy + 1) * w + ix] * (1.0f - wx) * wy * wz +
            in[(iz + 1) * w * h + (iy + 1) * w + ix + 1] * wx * wy * wz
        );
    } else {
        out[idx] = 0.0f; // handle boundary conditions by setting output to zero
    }
}
