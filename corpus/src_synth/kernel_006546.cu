// task: Map particle IDs to sorted indices (int, in-place).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int partition(int* ids, int left, int right) {
    int pivot = ids[right];
    int i = left - 1;
    for (int j = left; j <= right - 1; ++j) {
        if (ids[j] < pivot) {
            ++i;
            int temp = ids[i];
            ids[i] = ids[j];
            ids[j] = temp;
        }
    }
    int temp = ids[i + 1]; // Out-of-bounds read here
    ids[i + 1] = ids[right];
    ids[right] = temp;
    return i + 1;
}

extern "C" __global__ void kernel_entry(int* ids, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Perform in-place quicksort
    int left = 0, right = n - 1;
    while (left < right) {
        int pi = partition(ids, left, right);
        if (pi > tid) {
            right = pi - 1;
        } else if (pi < tid) {
            left = pi + 1;
        } else {
            break;
        }
    }
}
