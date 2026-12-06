// task: Test if unsorted int sets A and B are equal using hash tables.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* setA, const int* setB, bool* result, int sizeA, int sizeB) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= sizeA || blockIdx.y * blockDim.y + threadIdx.y >= sizeB) return;

    const int idxA = blockIdx.x * blockDim.x + threadIdx.x;
    const int idxB = blockIdx.y * blockDim.y + threadIdx.y;

    bool isEqual = false;
    if (setA[idxA] == setB[idxB]) {
        isEqual = true;
    }

    __syncthreads();

    // Injected WAW race
    result[blockIdx.z] = isEqual; // Removed the condition to allow multiple threads to write to the same address
}
