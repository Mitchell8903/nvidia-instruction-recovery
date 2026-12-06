// task: Difference of two sorted unsigned int arrays (A \ B) to a new array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to first sorted array, lenA - length of first array,
//         B - pointer to second sorted array, lenB - length of second array,
//         result - pointer to output array where the difference will be stored.
// bounds: A and B must be sorted in ascending order. All lengths are non-negative.
// launch: grid size (1), block size (lenA + lenB)
extern "C" __global__ void kernel_entry(const unsigned int* A, const unsigned int* B,
                                       const unsigned int lenA, const unsigned int lenB,
                                       unsigned int* result) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < lenA + lenB) {
        if (idx < lenA) {
            unsigned int valueA = A[idx];
            bool found = false;
            for (unsigned int j = 0; !found && j < lenB; ++j) {
                if (valueA == B[j]) {
                    found = true;
                    break;
                } else if (valueA < B[j]) {
                    result[idx] = valueA;
                    found = true;
                    break;
                }
            }
            if (!found) {
                result[idx] = valueA;
            }
        } else {
            unsigned int offset = idx - lenA;
            if (offset < lenB) {
                result[idx] = B[offset];
            }
        }
    }
}
