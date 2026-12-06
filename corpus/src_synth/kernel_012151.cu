// task: Cartesian product of two int arrays, storing unique pairs only.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr1 (input array 1), arr2 (input array 2), result (output array)
// bounds: arr1 and arr2 must be of size at least grid.x * blockDim.x and grid.y * blockDim.y respectively
// launch: gridDim.x * blockDim.x >= |arr1|, gridDim.y * blockDim.y >= |arr2|

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tidy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < gridDim.x * blockDim.x && tidy < gridDim.y * blockDim.y) {
        int value1 = arr1[idx];
        int value2 = arr2[tidy];

        // Ensure uniqueness by checking if the pair has already been stored
        bool unique = true;
        for (int i = 0; i < idx * gridDim.y + tidy; ++i) {
            if (result[i] == value1 && result[i + 1] == value2) {
                unique = false;
                break;
            }
        }

        // Store the pair if it's unique
        if (unique) {
            int nextIndex = atomicAdd((int*)&tidy, 2);
            if (nextIndex < gridDim.x * blockDim.x * gridDim.y * blockDim.y) {
                result[nextIndex + 1] = value1; // Out-of-bounds write: shift index by +1
                result[nextIndex + 2] = value2;
            }
        }
    }
}
