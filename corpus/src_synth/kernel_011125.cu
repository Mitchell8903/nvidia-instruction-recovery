// task: Merge two sorted int32 arrays for a LEFT ANTI-JOIN.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1: pointer to first array, n1: size of first array, a2: pointer to second array, n2: size of second array, out: pointer to output array
// bounds: 0 <= n1, 0 <= n2
// launch: gridSize * blockSize >= n1

extern "C" __global__ void kernel_entry(int* a1, int n1, int* a2, int n2, int* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n1) {
        bool is_unique = true;
        for (int i = 0; i <= n2 && a2[i] <= a1[idx]; ++i) { // Out-of-bounds write here
            if (a2[i] == a1[idx]) {
                is_unique = false;
                break;
            }
        }
        if (is_unique) {
            out[idx] = a1[idx];
        } else {
            out[idx] = -1; // or some other marker indicating not unique
        }
    }
}
