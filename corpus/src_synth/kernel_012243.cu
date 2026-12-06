// task: Intersection of two sorted `char` arrays, finding common characters.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr1 - first sorted char array
//         size1 - number of elements in arr1
//         arr2 - second sorted char array
//         size2 - number of elements in arr2
//         output - output buffer to store intersection results
// bounds: size1 and size2 are non-negative
// launch: size1 * size2 is safe for any grid/block configuration

extern "C" __global__ void kernel_entry(const char* arr1, int size1, const char* arr2, int size2, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size1) * size2) return;

    int i = idx / size2;
    int j = idx % size2;

    __shared__ char s_arr1[256];
    __shared__ char s_arr2[256];

    if (threadIdx.x < size1) s_arr1[threadIdx.x] = arr1[threadIdx.x];
    if (threadIdx.x < size2) s_arr2[threadIdx.x] = arr2[threadIdx.x];
    __syncthreads();

    // Injected OOB write vulnerability
    output[idx + 1] = '\0'; // Shifted index by +1

    if (i < size1 && j < size2 && s_arr1[i] == s_arr2[j]) {
        output[idx] = s_arr1[i];
    }
}
