// task: Sort `float` array using `__shfl_xor_sync` for bitonic compare-exchange operations
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *array, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int s = 1; s <= n; s *= 2) {
        if (tid + s < n) {
            array[tid + s] = array[tid];
        }
    }
}
