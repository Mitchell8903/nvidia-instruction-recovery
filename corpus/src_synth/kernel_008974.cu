// task: Build a suffix array for a small string in shared memory (int, SA-IS simplified)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   str - input string, n - length of the string, sa - output suffix array
// bounds: n <= 1024
// launch: grid stride loop with max block size of 1024

__device__ void sort(int* arr, int* sa, int n) {
    for (int i = 0; i < n; ++i) {
        sa[i] = i;
    }
    bool swapped;
    do {
        swapped = false;
        for (int i = 1; i < n; ++i) {
            if (arr[sa[i - 1]] > arr[sa[i]]) {
                int temp = sa[i - 1];
                sa[i - 1] = sa[i];
                sa[i] = temp;
                swapped = true;
            }
        }
    } while (swapped);
}

extern "C" __global__ void kernel_entry(int* str, int n, int* sa) {
    __shared__ int shared_str[1024];
    __shared__ int shared_sa[1024];

    int tid = threadIdx.x;
    if (tid < n) {
        shared_str[tid] = str[tid];
        shared_sa[tid] = sa[tid];
    }
    // Removed __syncthreads()

    sort(shared_str, shared_sa, n);

    if (tid < n) {
        sa[tid] = shared_sa[tid]; // Race condition here
    }
}
