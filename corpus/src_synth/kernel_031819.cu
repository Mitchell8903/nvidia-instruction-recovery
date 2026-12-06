// task: Calculate average speed per road link (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input data array (float)
// bounds: N - number of elements in the input array
// launch: Grid size should be at least 1, Block size should divide N without remainder

__device__ float sum(float* arr, int start, int end) {
    float local_sum = 0.0f;
    for (int i = start; i < end; ++i) {
        local_sum += arr[i];
    }
    return local_sum;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int start = idx;
    int end = min(start + blockDim.x, N);

    float local_sum = sum(in_data, start, end);
    __syncthreads();

    out_data[idx] = local_sum / (end - start); // Modified line
}
