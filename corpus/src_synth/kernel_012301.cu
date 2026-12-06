// task: Batched intersection of int arrays, using dynamic parallelism for parallel sub-problems.
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define MAX_BATCH_SIZE 128

__device__ bool intersect(int* a, int* b, int n) {
    for (int i = 0; i < n; ++i) {
        if (a[i] == b[i]) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int** batch_a, int** batch_b, bool* results, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < batch_size) {
        int n = batch_a[idx][0];
        if (n > MAX_BATCH_SIZE) {
            return;
        }
        __syncthreads(); // Move syncthreads before the write
        results[idx] = intersect(batch_a[idx] + 1, batch_b[idx] + 1, n);
    }
}
