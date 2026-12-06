// task: Partition int32 array around a pivot using a custom comparator.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* array, int n, int pivot) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Swap elements if the comparator condition is met
    if ((array[idx] < pivot) != (array[0] < pivot)) {
        for (long long i = idx; i > 0;) {
            i--;
            if ((array[i] < pivot) == (array[0] < pivot)) break;
            int temp = array[i];
            array[i + 1] = array[i]; // Out-of-bounds write here
            array[i] = temp;
        }
    }

    __syncthreads();
}
