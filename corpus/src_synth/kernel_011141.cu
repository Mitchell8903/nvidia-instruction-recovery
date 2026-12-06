// task: Build a hash index for char[N] column values mapping to lists of row IDs.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   hashTable: output array where hashes will be stored, rows: input array of row IDs, N: number of elements in rows
// bounds: N must be a multiple of blockDim.x and blockDim.y, gridDim.x * blockDim.x and gridDim.y * blockDim.y must be at least N
// launch: 2D grid with dimensions that cover all elements in the input array rows

extern "C" __global__ void kernel_entry(char* hashTable, int* rows, long long N) {
    const int rowId = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowId >= N) return;

    char key = rows[rowId];
    long long index = static_cast<long long>(key) % gridDim.x * blockDim.y + rowId % blockDim.y;
    
    // Ensure bounds for atomicAdd
    if (index < gridDim.x * blockDim.y * blockDim.x) {
        int* hashRow = reinterpret_cast<int*>(hashTable + index);
        *hashRow += rows[rowId];  // Injected WAW race: non-atomic write instead of atomicAdd
    }
}
