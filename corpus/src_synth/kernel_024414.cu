// task: Tricubic 3D interpolation for seismic volume data (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth, float x, float y, float z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int i = idx % width;
    int j = (idx / width) % height;
    int k = idx / (width * height);

    // Tricubic interpolation
    float x0 = floorf(x);
    float y0 = floorf(y);
    float z0 = floorf(z);
    float dx = x - x0;
    float dy = y - y0;
    float dz = z - z0;

    float v[4];
    for (int k1 = 0; k1 < 4; ++k1) {
        for (int j1 = 0; j1 < 4; ++j1) {
            for (int i1 = 0; i1 < 4; ++i1) {
                int ii = min(max(i + i1 - 2, 0), width - 1);
                int jj = min(max(j + j1 - 2, 0), height - 1);
                int kk = min(max(k + k1 - 2, 0), depth - 1);
                v[k1 * 16 + j1 * 4 + i1] = input[kk * width * height + jj * width + ii];
            }
        }
    }

    float result = 0;
    for (int k1 = 0; k1 < 4; ++k1) {
        for (int j1 = 0; j1 < 4; ++j1) {
            for (int i1 = 0; i1 < 4; ++i1) {
                float wx = (i1 == 2 ? 3 - dx : (i1 == 3 ? dx - 2 : abs(dx))) * (i1 == 2 ? 3 - dx : (i1 == 3 ? dx - 2 : abs(dx)));
                float wy = (j1 == 2 ? 3 - dy : (j1 == 3 ? dy - 2 : abs(dy))) * (j1 == 2 ? 3 - dy : (j1 == 3 ? dy - 2 : abs(dy)));
                float wz = (k1 == 2 ? 3 - dz : (k1 == 3 ? dz - 2 : abs(dz))) * (k1 == 2 ? 3 - dz : (k1 == 3 ? dz - 2 : abs(dz)));
                result += v[k1 * 16 + j1 * 4 + i1] * wx * wy * wz;
            }
        }
    }

    output[idx] = result;
}
