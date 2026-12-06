// task: Remove duplicate integer triangles from a sorted list
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n) {
    // args:   input - array of integers (sorted), n - number of elements in input
    // bounds: 0 <= i < n, 0 <= j < n, 0 <= k < n
    // launch: grid stride loop, bounds-checked access

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int val = input[idx];
    bool duplicate = false;

    for (long long i = 0; i <= idx; ++i) { // OOB read here
        if (input[i] == val) {
            duplicate = true;
            break;
        }
    }

    if (!duplicate) {
        // Write the unique value back to the output array
        input[idx] = val;
    } else {
        // Mark the position as -1 to indicate it's not a valid value
        input[idx] = -1;
    }
}
