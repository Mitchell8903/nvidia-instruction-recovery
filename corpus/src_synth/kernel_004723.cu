// task: Sort `float` array with a block-level Quick sort implementation (recursive calls simulated, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input array to be sorted; n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop with block size at least 2

extern "C" __global__ void kernel_entry(float* arr, int n) {
    __shared__ float shared[512];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        shared[threadIdx.x] = arr[idx];
    }

    int left = 0;
    int right = blockDim.x - 1;

    while (left < right) {
        for (int i = left; i < right; ++i) {
            if (shared[i] > shared[i + 1]) {
                float temp = shared[i];
                shared[i] = shared[i + 1];
                shared[i + 1] = temp;
            }
        }
        --right;

        for (int i = right; i > left; --i) {
            if (shared[i - 1] > shared[i]) {
                float temp = shared[i - 1];
                shared[i - 1] = shared[i];
                shared[i] = temp;
            }
        }
        ++left;
    }

    idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        arr[idx] = shared[threadIdx.x];
    }
}
