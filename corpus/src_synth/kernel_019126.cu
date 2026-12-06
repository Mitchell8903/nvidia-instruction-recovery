// task: Flow field median filtering (float, 5x5 window)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input flow field, size - number of elements
// bounds: size must be at least 25 (5x5 window)
// launch: grid stride loop, block size 1x1

__device__ float median(float a[5], float b[5]) {
    float sorted[10];
    for (int i = 0; i < 5; ++i) {
        sorted[i] = a[i];
        sorted[i + 5] = b[i];
    }
    for (int i = 0; i < 10; ++i) {
        for (int j = i + 1; j < 10; ++j) {
            if (sorted[j] < sorted[i]) {
                float temp = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = temp;
            }
        }
    }
    return sorted[5];
}

extern "C" __global__ void kernel_entry(float *data, int size) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx >= size - 24) return; // Ensure there's enough space for the window

    float a[5], b[5];

    for (int i = 0; i < 5; ++i) {
        a[i] = data[idx + i * size];
        b[i] = data[idx + (i + 5) * size];
    }

    float result = median(a, b);
    __syncthreads();

    data[idx + 13 * size] = result; // Out-of-bounds write: should be idx + 12 * size
}
