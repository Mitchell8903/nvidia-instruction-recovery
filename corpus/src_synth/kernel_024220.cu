// task: Tricubic 3D volume interpolation (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: source volume data (float), dest: destination volume data (float), x: input x coordinate, y: input y coordinate, z: input z coordinate, w: input width, h: input height, d: input depth, ow: output width, oh: output height, od: output depth
// bounds: src must be a valid 3D volume of size w * h * d. dest must have sufficient space to hold the interpolated values.
// launch: grid stride loop over the output dimensions

extern "C" __global__ void kernel_entry(float* src, float* dest, float x, float y, float z, int w, int h, int d, int ow, int oh, int od) {
    const int xi = blockIdx.x * blockDim.x + threadIdx.x;
    const int yi = blockIdx.y * blockDim.y + threadIdx.y;
    const int zi = blockIdx.z * blockDim.z + threadIdx.z;

    if (xi >= ow || yi >= oh || zi >= od) return;

    float fx = x + xi * w / ow;
    float fy = y + yi * h / oh;
    float fz = z + zi * d / od;

    int ix0 = floor(fx);
    int iy0 = floor(fy);
    int iz0 = floor(fz);

    float wx = fx - ix0;
    float wy = fy - iy0;
    float wz = fz - iz0;

    const int wdh = w * h * d;
    const int wh  = w * h;

    float v111, v121, v112, v122, v211, v221, v212, v222;
    if (ix0 >= 0 && ix0 < w - 1 && iy0 >= 0 && iy0 < h - 1 && iz0 >= 0 && iz0 < d) { // Out-of-bounds read here
        v111 = src[(iz0 * wh + iy0 * w + ix0)];
        v121 = src[(iz0 * wh + iy0 * w + ix0 + 1)];
        v112 = src[(iz0 * wh + (iy0 + 1) * w + ix0)];
        v122 = src[(iz0 * wh + (iy0 + 1) * w + ix0 + 1)];
        v211 = src[((iz0 + 1) * wh + iy0 * w + ix0)];
        v221 = src[((iz0 + 1) * wh + iy0 * w + ix0 + 1)];
        v212 = src[((iz0 + 1) * wh + (iy0 + 1) * w + ix0)];
        v222 = src[((iz0 + 1) * wh + (iy0 + 1) * w + ix0 + 1)];
    } else {
        v111 = 0.0f;
        v121 = 0.0f;
        v112 = 0.0f;
        v122 = 0.0f;
        v211 = 0.0f;
        v221 = 0.0f;
        v212 = 0.0f;
        v222 = 0.0f;
    }

    float v00 = (v111 * (1 - wx) + v211 * wx) * (1 - wy) + 
                (v121 * (1 - wx) + v221 * wx) * wy;

    float v01 = (v112 * (1 - wx) + v212 * wx) * (1 - wy) + 
                (v122 * (1 - wx) + v222 * wx) * wy;

    float v = (v00 * (1 - wz) + v01 * wz);

    dest[zi * ow * oh + yi * ow + xi] = v;
}
