// task: Batched Newton's method for N 2D float systems (2 equations, 2 variables)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input/output array of 2*N floats (x0, y0, x1, y1, ...)
// bounds: N > 0
// launch: 1 block with N threads

__device__ float f1(float x, float y) {
    return x * x + y * y - 1.0f;
}

__device__ float df1dx(float x, float y) {
    return 2.0f * x;
}

__device__ float df1dy(float x, float y) {
    return 2.0f * y;
}

__device__ float f2(float x, float y) {
    return x * x - y * y - 1.0f;
}

__device__ float df2dx(float x, float y) {
    return 2.0f * x;
}

__device__ float df2dy(float x, float y) {
    return -2.0f * y;
}

extern "C" __global__ void kernel_entry(float* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = x[2 * i];
    float yi = x[2 * i + 1];

    for (int j = 0; j < 10; ++j) {
        float f1i = f1(xi, yi);
        float df1idxi = df1dx(xi, yi);
        float df1dyi = df1dy(xi, yi);
        float f2i = f2(xi, yi);
        float df2idxi = df2dx(xi, yi);
        float df2dyi = df2dy(xi, yi);

        float det = df1idxi * df2dyi - df1dyi * df2idxi;

        if (det == 0.0f) {
            break;
        }

        float dx = -(df2dyi * f1i - df1dyi * f2i) / det;
        float dy = -(df1idxi * f2i - df2idxi * f1i) / det;

        xi += dx; // Plain write instead of atomicAdd
        yi += dy; // Plain write instead of atomicAdd
    }

    x[2 * i] = xi;
    x[2 * i + 1] = yi;
}
