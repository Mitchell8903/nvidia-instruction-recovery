// task: 1D forward Db2 DWT on float data (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: Input array of floats, length N.
// bounds: N is a power of two.
// launch: Grid size (1), Block size (N/2)
extern "C" __global__ void kernel_entry(float* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = blockDim.x * gridDim.x;

    // Local copy of the data
    __shared__ float shared_data[512];
    if (idx < n) {
        shared_data[threadIdx.x] = input_data[idx];
    }
    __syncthreads();

    // Length of the current level
    long long len = n;
    while (len > 1) {
        long long half_len = len / 2;
        for (long long j = threadIdx.x; j < half_len; j += blockDim.x) {
            float a = shared_data[j];
            float b = shared_data[j + half_len];
            shared_data[j] = (a + b) * 0.5f;
            shared_data[j + half_len] = (b - a) * 0.7071067812f; // sqrt(2)/2
        }
        __syncthreads();
        len /= 2;
    }

    if (idx < n / 2) {
        input_data[idx] = shared_data[idx];
    }
}
