// task: Store data from shared to global memory using strided writes (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *shared_data, double *global_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory to avoid race conditions
    __shared__ double s_data[256];
    s_data[threadIdx.x] = 0.0;
    __syncthreads();

    // Load data into shared memory using a grid-stride loop
    for (; idx < size; idx += blockDim.x * gridDim.x) {
        s_data[threadIdx.x] = shared_data[idx];
    }
    __syncthreads();

    // Store data from shared to global memory using strided writes
    for (int i = 0; i < blockDim.x; ++i) {
        if (idx + i < size) {
            global_data[idx + i] = s_data[i];
        }
    }
}
