// task: Test if sorted long long set A is a proper subset of sorted long long set B.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const long long* A, int sizeA,
    const long long* B, int sizeB,
    bool* result) {

    if (threadIdx.x == 0) {
        *result = true;
    }

    __syncthreads();

    for (int i = blockIdx.x; i < sizeA; i += gridDim.x) {
        if (*result == false) break;

        long long a = A[i];
        bool found = false;

        int left = 0, right = sizeB - 1;
        while (left <= right) {
            int mid = (left + right) / 2;
            if (B[mid] == a) {
                found = true;
                break;
            } else if (B[mid] < a) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        if (!found) {
            *result = false; // Plain non-atomic write instead of atomicCAS
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        *result &= sizeA < sizeB;
    }
}
