// task: Search `int` array for values that are factors of a given number `N`
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - target number to find factors of; arr - input int array; n - size of arr
// bounds: N >= 1, arr can be empty, n >= 0
// launch: at least one block with grid stride loop over arr

extern "C" __global__ void kernel_entry(int N, const int* arr, int n, int* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        if (arr[idx] != 0 && N % arr[idx] == 0) {
            out[idx] = arr[idx];
        } else {
            out[idx] = -1; // indicate not a factor
        }
    }
}
