// task: Union of two sorted int arrays, outputting the index mapping from input to output.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* in1,
    const int* in2,
    const int n1,
    const int n2,
    int* out,
    int* map1,
    int* map2
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = 0, j = 0;

    while (i < n1 && j < n2) {
        if (in1[i] <= in2[j]) {
            out[idx] = in1[i];
            map1[idx] = i;
            ++i;
        } else {
            out[idx] = in2[j];
            map2[idx] = j;
            ++j;
        }
        idx += blockDim.x * gridDim.x;
    }

    while (i < n1) {
        out[idx] = in1[i];
        map1[idx] = i;
        ++i;
        idx += blockDim.x * gridDim.x;
    }

    while (j < n2) {
        out[idx] = in2[j];
        map2[idx] = j;
        ++j;
        idx += blockDim.x * gridDim.x;
    }
}
