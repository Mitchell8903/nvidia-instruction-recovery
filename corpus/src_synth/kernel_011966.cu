// task: Union of two sorted int arrays, outputting to a pre-allocated maximum size buffer.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr1: pointer to first sorted array, arr2: pointer to second sorted array, out: pointer to output buffer, sz1: size of first array, sz2: size of second array, max_out: maximum size of output buffer
// bounds: 0 <= sz1 + sz2 <= max_out
// launch: grid-stride loop, block size must be at least 256
extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* out, int sz1, int sz2, int max_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = idx - blockIdx.x * blockDim.x * 256; // To handle block sizes > 256
    int j = 0;
    int k = 0;

    while (i < sz1 && j < sz2 && k < max_out) {
        if (arr1[i] <= arr2[j]) {
            out[k] = arr1[i++]; // WAW race here
        } else {
            out[k] = arr2[j++];
        }
        k++;
    }

    while (i < sz1 && k < max_out) {
        out[k++] = arr1[i++];
    }

    while (j < sz2 && k < max_out) {
        out[k++] = arr2[j++];
    }
}
