// task: Batched matrix transpose (half, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   M     - number of rows in each matrix
//         N     - number of columns in each matrix
//         batch - batch size
// bounds: M and N are positive, batch is positive
// launch: (M * N) x batch blocks, 1 thread per block

extern "C" __global__ void kernel_entry(int* data, int M, int N, int batch) {
    const long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx >= M * N) return;

    const long long row = idx / N;
    const long long col = idx % N;

    const int src_idx = row + col * M;
    const int dst_idx = col + row * N;

    if (threadIdx.x < 256) {
        __syncthreads();
    }

    data[dst_idx] = data[src_idx];
}
