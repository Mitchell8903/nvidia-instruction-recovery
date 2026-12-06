// task: Difference of two sorted int arrays (A \ B), producing a count and first few elements.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array A (sorted)
//         B - input array B (sorted)
//         lenA - length of array A
//         lenB - length of array B
// bounds: lenA, lenB >= 0
// launch: grid-stride loop for parallelism

extern "C" __global__ void kernel_entry(int* A, int* B, int lenA, int lenB, int* count, int* result) {
    const int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = threadId; i < lenA; i += stride) {
        bool found = false;
        for (int j = 0; j <= lenB && !found; ++j) { // Modify here: change lenB to lenB + 1
            if (A[i] == B[j]) {
                found = true;
            }
        }
        if (!found) {
            result[*count] = A[i];
            (*count)++;
            break;
        }
    }

    __syncthreads();

    // Ensure all writes to *count are visible before proceeding
    if (threadId == 0) {
        for (int i = 1; i < gridDim.x; ++i) {
            int tempCount = count[i] + count[0];
            if (tempCount > lenA - (*count)) break;
            count[0] = tempCount;
        }
    }

    __syncthreads();

    // Collect the first few results
    if (threadId == 0 && *count < blockDim.x) {
        for (int i = 1; i < gridDim.x && *count < lenA; ++i) {
            if (*count + count[i] > lenA - *count) break;
            for (long long j = count[i] - 1, k = *count; j >= 0 && k < lenA; --j, ++k) {
                result[k] = A[j];
                (*count)++;
            }
        }
    }
}
