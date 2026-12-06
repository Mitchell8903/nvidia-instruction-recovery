// task: Merge sorted vehicle lists from adjacent segments (int)
// injection_type: oob_read

// args:   A1 - pointer to first segment of sorted integers
//        A2 - pointer to second segment of sorted integers
//        N1 - number of elements in the first segment
//        N2 - number of elements in the second segment
// bounds: N1 and N2 are non-negative
// launch: (N1 + N2, 1)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A1, int* A2, int* B, int N1, int N2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N1 + N2) return;

    int i = idx < N1 ? 0 : N1; // Change: remove the check i < N1
    int j = idx >= N1 ? idx - N1 : 0;
    int k = idx;

    while (i >= 0 && j < N2) {
        if (A1[i] > A2[j]) {
            B[k--] = A1[i--];
        } else {
            B[k--] = A2[j++];
        }
    }

    while (i >= 0) {
        B[k--] = A1[i--];
    }

    while (j < N2) {
        B[k--] = A2[j++];
    }
}
