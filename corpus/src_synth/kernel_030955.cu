// task: Resample trace linear interpolation, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_THREADS 256

__device__ float interpolate(float x0, float y0, float x1, float y1, float x) {
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    const float* __restrict__ output_x,
    float* __restrict__ output,
    int input_size,
    int output_size
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= output_size) return;

    int idx0 = tid - 1;
    int idx1 = tid;

    if (idx0 < 0 || idx1 >= input_size) return;

    float x0 = output_x[idx0];
    float x1 = output_x[idx1];
    float y0 = input[idx0];
    float y1 = input[idx1];

    float x = output_x[tid];
    output[tid] = interpolate(x0, y0, x1, y1, x);

    // Injected out-of-bounds write vulnerability
    output[tid + 1] = y1; // Shifted write index by +1
}
