// task: Resample a dataset of doubles using generated bootstrap indices.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input data to resample
// bounds: N is number of elements in x; indices are within [0, N-1]
// launch: 2D grid-stride loop with blockDim.x = blockDim.y = block_size

extern "C" __global__ void kernel_entry(double* x, long long* indices, double* output, int N, int resample_count) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= N * resample_count) return;

    long long idx = indices[thread_id];
    if (idx < 0 || idx >= N) return; // bounds check

    output[thread_id] = x[idx];
}
