// task: Calculate Manhattan distance (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputA - pointer to the first array of floats
//         inputB - pointer to the second array of floats
//         output - pointer to the output array of floats
//         n      - number of elements in each array
// bounds: inputA, inputB, and output must be valid pointers for at least n floats
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* inputA, const float* inputB, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float distance = 0.0f;
        for (int i = 0; i <= n; ++i) { // OOB WRITE HERE: changed '<' to '<='
            distance += fabs(inputA[idx * n + i] - inputB[idx * n + i]);
        }
        output[idx] = distance;
    }
}
