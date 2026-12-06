// task: Intersection of two sorted long long arrays, returning a boolean if not empty.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr1: pointer to first sorted array
//         size1: size of the first array
//         arr2: pointer to second sorted array
//         size2: size of the second array
// bounds: arr1 and arr2 are sorted in ascending order
// launch: grid-stride loop, launch config to cover all elements

__device__ bool intersect(const long long* arr1, int size1, const long long* arr2, int size2) {
    int idx1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx1 >= size1) return false;

    __shared__ long long sharedArr1[256];
    sharedArr1[threadIdx.x] = arr1[idx1];
    // Injected barrier divergence
    if (threadIdx.x < 128) __syncthreads();

    for (int i = 0; i < size2; ++i) {
        if (sharedArr1[threadIdx.x] == arr2[i]) {
            return true;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(const long long* arr1, int size1, const long long* arr2, int size2, bool* result) {
    *result = intersect(arr1, size1, arr2, size2);
}
