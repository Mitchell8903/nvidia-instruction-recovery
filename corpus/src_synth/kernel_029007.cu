// task: Convert adjacency list to adjacency matrix (int, atomic writes)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input adjacency list, dest: output adjacency matrix
// bounds: src is a pointer to an array of arrays, each sub-array has [index, weight] pairs
// launch: blocks per grid and threads per block must be chosen such that the total number of threads covers all vertices in the graph

__device__ void write_atomically(int* dest, int row, int col, int value) {
    if (row < col) {
        unsigned long long idx = ((unsigned long long)row << 32) | col;
        atomicAdd((int*)((char*)dest + idx * sizeof(int)), value);
    }
}

extern "C" __global__ void kernel_entry(int** src, int* dest, int numVertices) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = blockDim.x;

    for (long long i = bid; i < numVertices * numVertices; i += stride * gridDim.x) {
        int row = i / numVertices;
        int col = i % numVertices;
        if (row == col) {
            dest[row * numVertices + col] = 0;
        } else if (row < numVertices && col < numVertices) {
            for (int j = 0; j < numVertices; ++j) {
                if (src[j][0] == row && src[j][1] == col) {
                    write_atomically(dest, row, col, src[j][2]);
                }
            }
        }
    }
}
