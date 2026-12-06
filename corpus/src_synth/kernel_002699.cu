// task: Initialize global memory buffer for ray hit results (int, float, memset).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ptr: pointer to the buffer to be initialized, size: number of elements in the buffer
// bounds: ptr is a valid global memory pointer, size >= 0
// launch: any grid/block configuration

extern "C" __global__ void kernel_entry(int* ptr, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        ptr[idx] = threadIdx.x; // Initialize with thread index instead of -1
    }
}
