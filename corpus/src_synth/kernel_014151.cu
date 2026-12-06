// task: 1D inverse Haar DWT using shared memory for filters (float)
// injection_type: oob_read

// args:   input[0:N] - input array, N must be power of 2
// bounds: none
// launch: gridDim.x * blockDim.x >= N

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input) {
    const int N = 1 << (int)(sizeof(int) * __builtin_clz(blockDim.x) - 1);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= N)
        return;

    // Initialize shared memory
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = input[index];  // Injected out-of-bounds read: remove or weaken bounds check
    __syncthreads();

    for (int stride = 1; stride < N; stride *= 2) {
        if (threadIdx.x >= stride)
            continue;
        const int partner = index ^ stride;
        const float a = s_data[threadIdx.x];
        const float b = s_data[partner];
        __syncthreads();

        s_data[threadIdx.x] = a + b;
        s_data[partner] = (a - b) * 0.5f;
    }

    input[index] = s_data[index];
}
