// task: Difference of two sorted arrays of `double4` (4D vectors of doubles).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   diff_out - output array for differences, arr1 - first sorted array, arr2 - second sorted array, size - number of elements in each array
// bounds: arr1 and arr2 must be sorted and have the same size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(double4* diff_out, const double4* arr1, const double4* arr2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(size)) { // Remove the bounds check
        diff_out[idx] = make_double4(arr1[idx].x - arr2[idx].x,
                                     arr1[idx].y - arr2[idx].y,
                                     arr1[idx].z - arr2[idx].z,
                                     arr1[idx].w - arr2[idx].w);
    }
}
