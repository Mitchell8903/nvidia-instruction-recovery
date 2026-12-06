// task: Linear search `int` array for first occurrence with `__ldg` for L2 cache hint
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* d_array, int size, int target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    while (idx < static_cast<long long>(size)) {
        // Missing sync here
        __shared__ int shared_val;
        if (threadIdx.x == 0) {
            shared_val = d_array[idx];
        }
        __syncthreads();

        int val = shared_val;
        if (val == target) {
            idx += gridDim.x * blockDim.x;
        } else {
            ++idx;
        }
    }
}
