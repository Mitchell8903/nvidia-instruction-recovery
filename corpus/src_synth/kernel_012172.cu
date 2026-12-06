// task: Test if a sorted set of (int, int) tuples A is a subset of B.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* A_keys, const int* A_vals, const int* B_keys, const int* B_vals, bool* result, int A_size, int B_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A_size) {
        int key = A_keys[idx];
        int val = A_vals[idx];
        int B_idx = 0;
        while (B_idx < B_size && B_keys[B_idx] < key) {
            ++B_idx;
        }
        // WAW data race vulnerability introduced here
        if (B_idx == B_size || B_keys[B_idx] != key || B_vals[B_idx] != val) {
            *result = false;
            return;
        } else {
            *result = true;  // Multiple threads can write to *result
        }
    }
}
