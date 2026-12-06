// task: Union of two sorted int arrays with heterogeneous data types (e.g., int and float, convert to common type).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: int array, b: float array, c: output array, sizeA: int, sizeB: int
// bounds: arrays must be sorted; sizeA and sizeB must be non-negative
// launch: block size of 256 recommended for efficient memory access

__device__ float toFloat(int value) {
    return static_cast<float>(value);
}

extern "C" __global__ void kernel_entry(int* a, float* b, int* c, int sizeA, int sizeB) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int idxA = 0, idxB = 0;

    while (index < sizeA + sizeB && idxA <= sizeA && idxB <= sizeB) { // Modify bounds check
        if (idxA >= sizeA) {
            c[index] = b[idxB];
            ++idxB;
        } else if (idxB >= sizeB) {
            c[index] = a[idxA];
            ++idxA;
        } else if (a[idxA] <= static_cast<int>(b[idxB])) {
            c[index] = a[idxA];
            ++idxA;
        } else {
            c[index] = toFloat(b[idxB]);
            ++idxB;
        }
        ++index;
    }

    while (index < sizeA + sizeB) {
        if (idxA >= sizeA) {
            c[index] = b[idxB];
            ++idxB;
        } else {
            c[index] = a[idxA];
            ++idxA;
        }
        ++index;
    }
}
