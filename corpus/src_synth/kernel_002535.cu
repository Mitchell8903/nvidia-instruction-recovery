// task: Batched 3D IFFT Y-axis pass for float2 data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input data in global memory (float2), N: size of 1D dimension, batch_size: number of batches
// bounds: N is a power of 2, batch_size > 0
// launch: gridDim.x = ceil(batch_size / blockDim.x)

extern "C" __global__ void kernel_entry(float2* d_in, int N) {
    const int batch_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_id >= gridDim.x) return;

    for (int k = 0; k < N; ++k) {
        // Bounds check for global memory access
        int idx = batch_id * N + k;
        if (idx >= N * gridDim.x) break;

        float2 v = d_in[idx];
        float re = v.x, im = v.y;
        if (threadIdx.x % 2 == 0) {
            re = -re;
        }
        v.x = re; v.y = im;
        d_in[idx] = v;
    }
}
