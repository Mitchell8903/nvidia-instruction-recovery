// task: Union of two sorted unsigned int arrays to a new array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr1: pointer to the first input array
//         n1: size of the first input array
//         arr2: pointer to the second input array
//         n2: size of the second input array
// bounds: arr1 and arr2 are sorted in ascending order
// launch: grid-stride loop, dynamic shared memory
extern "C" __global__ void kernel_entry(const unsigned int* arr1, int n1, const unsigned int* arr2, int n2, unsigned int* result) {
    extern __shared__ unsigned int shared[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i1 = 0, i2 = 0;

    // Load data into shared memory
    if (idx < n1) shared[idx] = arr1[idx];
    else shared[idx] = UINT_MAX;
    __syncthreads();

    // Merge arrays using grid-stride loop
    while (i1 + blockIdx.x * blockDim.x < n1 && i2 + blockIdx.x * blockDim.x < n2) {
        int val1 = shared[i1 + blockIdx.x * blockDim.x];
        int val2 = arr2[i2 + blockIdx.x * blockDim.x];

        if (val1 <= val2) {
            result[idx] = val1;
            i1++;
        } else {
            result[idx] = val2;
            i2++;
        }

        idx += gridDim.x * blockDim.x;
    }
}
