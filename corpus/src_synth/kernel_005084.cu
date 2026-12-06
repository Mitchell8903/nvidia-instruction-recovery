// task: Search `int` array for first element that is a power of 2
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements)
// bounds: 0 <= n <= 1024
// launch: grid stride loop, 1 block, n threads

__device__ int is_power_of_2(int x) {
    return x && !(x & (x - 1));
}

extern "C" __global__ void kernel_entry(int* arr, int n, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) {
        return;
    }

    if (is_power_of_2(arr[idx])) {
        *result = static_cast<int>(idx);  // Injected non-atomic write
    }
}
