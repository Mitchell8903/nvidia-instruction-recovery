// task: Consolidate small connected components into a single element (int component ID)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr: input array, size: number of elements in arr, ids: output array for component IDs
// bounds: arr and ids must be at least size elements long
// launch: grid-stride loop, linear global memory access

extern "C" __global__ void kernel_entry(int* arr, int size, int* ids) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size) {
        int value = arr[tid];
        for (int i = 0; i < size; ++i) {
            if (arr[i] == value) {
                ids[tid] = i;
                break;
            }
        }
    }
}
