// task: Sort `int` array by custom predicate involving modulo and division
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input array to sort; n - number of elements in the array
// bounds: n > 0, arr is valid for [0, n)
// launch: (1, n) or (n/32, 32)

__device__ __forceinline__ int customPredicate(int a, int b) {
    return ((a % 7) * (b / 3)) < ((b % 5) * (a / 4));
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n) return;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i <= n - 1; i += blockDim.x * gridDim.x) { // Modify here: change < to <=
        for (int j = i + 1; j < n; j++) {
            if (customPredicate(arr[j], arr[i])) {
                int temp = arr[i];
                arr[i] = arr[j]; // Modify here: change i to i+1
                arr[j] = temp;
            }
        }
    }
}
