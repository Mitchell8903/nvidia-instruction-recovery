// task: Difference of two sorted int arrays (A \ B) using thread-local filtering.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int nA, int nB) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA) return;

    int a = A[idx];
    bool found = false;
    for (int i = 0; !found && i < nB; ++i) {
        if (B[i] == a) {
            found = true;
        } else if (B[i] > a) {
            break;
        }
    }

    result[idx] = -1; // Remove the conditional write
}
