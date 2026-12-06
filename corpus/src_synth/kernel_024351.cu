// task: Trilinear 3D interpolation for signed int8 volume
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   volume: pointer to the input 3D signed int8 volume, dims: dimensions of the volume, x, y, z: coordinates for interpolation, result: pointer to store the interpolated value
// bounds: volume is a 3D array with dimensions [w, h, d], 0 <= x < w, 0 <= y < h, 0 <= z < d
// launch: grid-stride loop over (x, y, z) coordinates, block size as per the data size

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(const signed char* volume, int w, int h, int d, float x, float y, float z, signed char* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < w * h * d) {
        int i = idx % w;
        int j = (idx / w) % h;
        int k = idx / (w * h);

        float tx = x - floorf(x);
        float ty = y - floorf(y);
        float tz = z - floorf(z);

        int ix0 = min(i, w);  // Out-of-bounds read: change to i + 1
        int iy0 = min(j, h);
        int iz0 = min(k, d);
        int ix1 = min(ix0 + 1, w);
        int iy1 = min(iy0 + 1, h);
        int iz1 = min(iz0 + 1, d);

        float wx = tx;
        float wy = ty;
        float wz = tz;

        signed char v000 = volume[iz0 * w * h + iy0 * w + ix0];
        signed char v100 = volume[iz0 * w * h + iy0 * w + ix1];
        signed char v010 = volume[iz0 * w * h + iy1 * w + ix0];
        signed char v110 = volume[iz0 * w * h + iy1 * w + ix1];
        signed char v001 = volume[iz1 * w * h + iy0 * w + ix0];
        signed char v101 = volume[iz1 * w * h + iy0 * w + ix1];
        signed char v011 = volume[iz1 * w * h + iy1 * w + ix0];
        signed char v111 = volume[iz1 * w * h + iy1 * w + ix1];

        float r00 = v000 * (1 - wx) + v100 * wx;
        float r10 = v010 * (1 - wx) + v110 * wx;
        float r01 = v001 * (1 - wx) + v101 * wx;
        float r11 = v011 * (1 - wx) + v111 * wx;

        float r0 = r00 * (1 - wy) + r10 * wy;
        float r1 = r01 * (1 - wy) + r11 * wy;

        signed char interpolatedValue = static_cast<signed char>(clamp(r1, 0.0f, 255.0f));
        result[idx] = interpolatedValue;
    }
}
