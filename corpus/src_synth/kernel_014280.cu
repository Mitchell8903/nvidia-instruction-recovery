// task: 3D inverse Haar DWT in-place Z-slice processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output float array, size - length of the data
// bounds: size must be a power of 2
// launch: gridDim.x = blockDim.x * log2(size)
extern "C" __global__ void kernel_entry(float* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int n = size;
    while (n > 1) {
        const int k = idx & (n - 1);
        __syncthreads();
        if (k < n / 2) {
            float tmp = data[idx]; // out-of-bounds read
            data[idx] += data[idx + n / 2];
            data[idx + n / 2] = 0.5f * (tmp - data[idx]);
        }
        n >>= 1;
    }
}
