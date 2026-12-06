// task: CEM 3D interpolation trilinear (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input 3D array, shape (W, H, D)
//        x    - interpolation coordinates in [0, W), [0, H), [0, D) as float
//        out  - output interpolated value as float pointer
// bounds: W, H, D are positive integers
// launch: gridDim.x * blockDim.x must be at least W, gridDim.y * blockDim.y at least H, gridDim.z * blockDim.z at least D

extern "C" __global__ void kernel_entry(float* data, float* x, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long i = static_cast<long long>(x[idx * 3]);
    long long j = static_cast<long long>(x[idx * 3 + 1]);
    long long k = static_cast<long long>(x[idx * 3 + 2]);

    // Bounds check
    if (i < 0 || i >= gridDim.x - 1 ||
        j < 0 || j >= gridDim.y - 1 ||
        k < 0 || k >= gridDim.z - 1) {
        out[idx] = 0.0f;
        return;
    }

    // Trilinear interpolation
    float wu = x[idx * 3] - i;
    float wv = x[idx * 3 + 1] - j;
    float ww = x[idx * 3 + 2] - k;

    float c1 = data[i * gridDim.y * gridDim.z + j * gridDim.z + k];
    float c2 = data[(i + 1) * gridDim.y * gridDim.z + j * gridDim.z + k];
    float c3 = data[i * gridDim.y * gridDim.z + (j + 1) * gridDim.z + k];
    float c4 = data[(i + 1) * gridDim.y * gridDim.z + (j + 1) * gridDim.z + k];

    float c5 = data[i * gridDim.y * gridDim.z + j * gridDim.z + (k + 1)];
    float c6 = data[(i + 1) * gridDim.y * gridDim.z + j * gridDim.z + (k + 1)];
    float c7 = data[i * gridDim.y * gridDim.z + (j + 1) * gridDim.z + (k + 1)];
    float c8 = data[(i + 1) * gridDim.y * gridDim.z + (j + 1) * gridDim.z + (k + 1)];

    float f1 = c1 * (1 - wu) + c2 * wu;
    float f2 = c3 * (1 - wu) + c4 * wu;

    float f3 = c5 * (1 - wu) + c6 * wu;
    float f4 = c7 * (1 - wu) + c8 * wu;

    float f5 = f1 * (1 - wv) + f2 * wv;
    float f6 = f3 * (1 - wv) + f4 * wv;

    out[idx] = f5 * (1 - ww) + f6 * ww; // WAW data race here
}
