// task: Batched graph transposition for multiple graphs (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of nodes in each graph
// bounds: n > 0, batch_size > 0
// launch: gridDim.x * blockDim.x >= batch_size
extern "C" __global__ void kernel_entry(const int* input, int* output, int n, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const int* in_ptr = input + idx * n * n;
    int* out_ptr = output + idx * n * n;

    __shared__ int shared_in[256];

    for (int i = 0; i < n; ++i) {
        shared_in[threadIdx.x] = in_ptr[i];
        if (threadIdx.x % 2 == 0) __syncthreads();

        for (int j = 0; j < n; ++j) {
            if (i != j) {
                out_ptr[j * n + i] = shared_in[j];
            }
        }
        if (threadIdx.x % 2 == 1) __syncthreads();
    }
}
