// task: Sort `float` array by custom predicate involving sin/cos of value
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float key = data[idx];
    int i = idx - 1;

    while (i >= 0 && sinf(data[i]) > sinf(key)) {
        data[i + 1] = data[i]; // Missing __syncthreads()
        i -= 1;
    }
    data[i + 1] = key; // Potential read-after-write race here
}
