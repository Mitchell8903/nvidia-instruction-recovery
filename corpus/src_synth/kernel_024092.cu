// task: Cooperative groups Muller's method for float, coordinating search within a complex plane region
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, y0 - initial guess coordinates
// bounds: grid size is at least 2x2 to avoid division by zero in group stride loops
// launch: 1D block, with grid size equal to the number of complex points to evaluate

extern "C" __global__ void kernel_entry(float *x0, float *y0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    __shared__ float x[2], y[2];
    x[0] = x0[idx];
    y[0] = y0[idx];
    x[1] = 0.0f;
    y[1] = 0.0f;
    __syncthreads();

    for (int i = 0; i < 4; ++i) {
        float fx = x[i % 2], fy = y[i % 2];
        float fxx = fx * fx, fyy = fy * fy;
        float fx3 = fxx * fx, fxy = fx * fyy;
        float fyy3 = fyy * fyy;

        // Injected write-after-write race
        x[(i + 1) % 2] = fx3 - 3.0f * fxy + 1.0f;  // Non-atomic write
        y[(i + 1) % 2] = fxy - fyy3 - 3.0f * fx3;  // Non-atomic write
    }

    __syncthreads();
    x0[idx] = x[1];
    y0[idx] = y[1];
}
