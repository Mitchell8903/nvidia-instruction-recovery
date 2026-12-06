// task: Sort `float` array using a global memory Odd-Even Transposition sort with multiple passes
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output float array to be sorted
// bounds: arr is at least of size 2
// launch: grid stride loop, block size must be 1
extern "C" __global__ void kernel_entry(float* arr) {
    long long n = 0; // number of elements in the array
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        n = gridDim.x * blockDim.x * 2;
    }
    __syncthreads();

    for (long long pass = 0; pass < n; pass += 2) {
        long long idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n / 2) break;

        long long oddIdx = idx * 2 + 1;
        float value = arr[oddIdx];
        bool swapped = false;

        if (pass % 2 == 0 && oddIdx < n - 1) {
            if (value < arr[oddIdx + 1]) {
                arr[oddIdx] = arr[oddIdx + 1]; // WAW race here
                arr[oddIdx + 1] = value;
                swapped = true;
            }
        } else if (pass % 2 != 0 && oddIdx > 0) {
            if (value < arr[oddIdx - 1]) {
                arr[oddIdx] = arr[oddIdx - 1]; // WAW race here
                arr[oddIdx - 1] = value;
                swapped = true;
            }
        }

        __syncthreads();

        if (!swapped) break;
    }
}
