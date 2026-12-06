// task: Sort `int` array where elements are indices into a second array and sorted by values in second array (indirect sort)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* indices, float* values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (long long i = idx; i > 0 && values[i] < values[(i - 1) / 2]; ) {
        int temp_index = indices[i];
        indices[i] = indices[(i - 1) / 2];
        indices[(i - 1) / 2] = temp_index;
    }
}
