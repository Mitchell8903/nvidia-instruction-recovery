// task: Convert HYB to COO format (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - size of the input matrix, dataHYB - HYB format data array, rowPtrCOO - COO format row pointer array, colIdxCOO - COO format column index array, valuesCOO - COO format value array
// bounds: N > 0, dataHYB is at least of size (N + 1) * 3, rowPtrCOO and colIdxCOO are at least of size N + 1, valuesCOO has enough space for non-zero elements
// launch: Grid size N/256, block size 256

extern "C" __global__ void kernel_entry(int N, float* dataHYB, int* rowPtrCOO, int* colIdxCOO, float* valuesCOO) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        for (int j = 0; j < 3; ++j) {
            int pos = idx * 3 + j;
            rowPtrCOO[idx] += (dataHYB[pos] != 0.0f);
        }
    }
    // Removed __syncthreads() here

    if (idx < N) {
        for (int i = 1; i <= idx; ++i) {
            rowPtrCOO[i] += rowPtrCOO[i - 1];
        }
    }

    __syncthreads();

    if (idx < N) {
        int start = rowPtrCOO[idx];
        int end = rowPtrCOO[idx + 1];
        for (int j = 0; j < 3; ++j) {
            long long pos = idx * 3 + j;
            if (dataHYB[pos] != 0.0f) {
                valuesCOO[start] = dataHYB[pos]; // Race condition here
                colIdxCOO[start] = j;
                start++;
            }
        }
    }
}
