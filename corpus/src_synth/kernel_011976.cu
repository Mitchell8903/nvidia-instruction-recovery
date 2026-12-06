// task: Intersection of two sorted short arrays, writing to a compact result array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a1 - first input array, n1 - number of elements in a1
//         a2 - second input array, n2 - number of elements in a2
//         result - output array for the intersection, max_size - maximum size of the result array
// bounds: 0 <= n1, 0 <= n2, 0 <= max_size
// launch: grid stride loop, linear memory access

extern "C" __global__ void kernel_entry(const short* a1, const short* a2, short* result, int n1, int n2, int max_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_size) return;

    int i = 0, j = 0;
    while (i < n1 && j < n2) {
        if (a1[i] == a2[j]) {
            result[idx] = a1[i]; // WAW race introduced here
            i++;
            j++;
        } else if (a1[i] < a2[j]) {
            i++;
        } else {
            j++;
        }
    }

    __syncthreads();
}
