// task: Newton polynomial 1D interpolation (N=3 points, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_values[4] - float array of 4 x-values (x0, x1, x2, x3)
//         y_values[4] - float array of 4 y-values (y0, y1, y2, y3)
//         xi        - float input value at which to interpolate
// bounds: 0 <= i < gridDim.x * blockDim.x where i = blockIdx.x * blockDim.x + threadIdx.x
// launch: N=3 points, x_values and y_values must be allocated with size >= 4
extern "C" __global__ void kernel_entry(float* x_values, float* y_values, float xi) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float x0 = x_values[0];
        float x1 = x_values[1];
        float x2 = x_values[2]; // Changed from x_values[3] to introduce OOB read
        float x3 = x_values[3];

        float y0 = y_values[0];
        float y1 = y_values[1];
        float y2 = y_values[2];
        float y3 = y_values[3];

        float h = x1 - x0;

        __shared__ float a[4];
        a[0] = y0;
        a[1] = (y1 - y0) / h;
        a[2] = ((y2 - y1) / h - a[1]) / h;
        a[3] = (((y3 - y2) / h - (y2 - y1) / h) / h - a[2]) / h;

        __syncthreads();

        float result = a[0];
        result += a[1] * (xi - x0);
        result += a[2] * (xi - x0) * (xi - x1);
        result += a[3] * (xi - x0) * (xi - x1) * (xi - x2);

        // Store or use the result as needed
    }
}
