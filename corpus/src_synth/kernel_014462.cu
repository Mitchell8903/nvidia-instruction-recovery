// task: 1D forward Db2 DWT on float data with explicit filter application using gather/scatter
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data (input/output array of float), N (size of the input array)
// bounds: N must be a power of 2
// launch: grid size = ceil(N/1024), block size = 1024

__device__ float filter[6] = {1.0f, -1.5f, 2.0f, -1.5f, 1.0f};

extern "C" __global__ void kernel_entry(float* data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_data[6];

    // Gather
    for (int i = 0; i < 5; ++i) {
        int src_idx = idx - i;
        if (src_idx >= 0 && src_idx < N) {
            shared_data[i] = data[src_idx];
        } else {
            shared_data[i] = 0.0f;
        }
    }

    // Compute
    float result = filter[0] * shared_data[0] +
                   filter[1] * shared_data[1] +
                   filter[2] * shared_data[2] +
                   filter[3] * shared_data[3] +
                   filter[4] * shared_data[4];

    // Scatter
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Introduce barrier divergence
    }
    data[idx] = result;
}
