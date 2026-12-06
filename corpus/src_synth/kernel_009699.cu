// task: Compute the area under the curve using Simpson's rule (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input array of x values (float*), y: input array of y values (float*), n: number of points per curve (int), result: output array for areas (float*)
// bounds: x and y must have at least 3*n elements, with x[0] < x[n-1], result must be of size n
// launch: gridDim.x * blockDim.x >= n/2
extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) {
        float x1 = x[i * 2];
        float y1 = y[i * 2];
        float x2 = x[i * 2 + 1];
        float y2 = y[i * 2 + 1];
        float area = (x2 - x1) * (y1 + y2) / 3.0f;
        result[blockIdx.x] += area; // Non-atomic write instead of atomicAdd
    }
}
