// task: Identify unique grid cell IDs and their start/end indices in sorted array (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr: input sorted array of integers, N: number of elements, gridIDs: output array to store unique grid cell IDs, gridStarts: output array to store start indices, gridEnds: output array to store end indices, numGrids: pointer to store the number of unique grid cells
// bounds: arr is sorted in ascending order, N > 0
// launch: Grid and block sizes are chosen such that each thread processes a range of elements

extern "C" __global__ void kernel_entry(int* arr, int N, int* gridIDs, int* gridStarts, int* gridEnds, int* numGrids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int currID = arr[idx];
    int startIdx = idx;
    int endIdx = idx;

    // Find the range of elements with the same value
    while (idx < N - 1 && arr[idx] == arr[idx + 1]) {
        ++idx;
        ++endIdx;
    }

    // Store the result in global memory
    if (threadIdx.x == 0) {
        gridIDs[*numGrids] = currID;  // OOB read here, as *numGrids might be equal to or greater than the allocated size of gridIDs
        gridStarts[*numGrids] = startIdx;
        gridEnds[*numGrids] = endIdx;
        ++(*numGrids);
    }

    // Synchronize to ensure all writes are completed before returning
    __syncthreads();
}
