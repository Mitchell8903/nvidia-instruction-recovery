// task: Mean Shift: Shift each float point by its mean shift vector
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input array of points
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of elements in data
// launch: 1 block per point, at least one thread per element

extern "C" __global__ void kernel_entry(float* data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum_x = 0.0f;
    float sum_y = 0.0f;
    int count = 0;

    // Compute mean shift vector
    for (long long i = idx; i < gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) {
        sum_x += data[i * 2];
        sum_y += data[i * 2 + 1];
        count++;
    }
    __syncthreads();

    float mean_shift_x = sum_x / (float)count;
    float mean_shift_y = sum_y / (float)count;

    // Apply mean shift vector
    data[idx * 2] -= mean_shift_x;
    data[idx * 2 + 1] -= mean_shift_y;
}
