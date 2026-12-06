// task: Apply a permutation matrix to a vector, int indices, float values.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pmat: pointer to permutation matrix (int*), vec: pointer to input vector (float*), out: pointer to output vector (float*)
// bounds: pmat is a square matrix with dimensions nxn, vec and out are of length n
// launch: grid size (1, 1, 1) with block size (n, 1, 1)

extern "C" __global__ void kernel_entry(int* pmat, float* vec, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float result = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (pmat[idx * n + i] != -1) { // Assuming -1 is a valid sentinel value indicating no mapping
            int mappedIdx = pmat[idx * n + i];
            if (mappedIdx >= 0 && mappedIdx < n) {
                result += vec[mappedIdx]; // Swap the order of read and write
                out[idx] = result; // Remove this line to introduce WAR race
            }
        }
    }

    out[idx] = result; // Ensure correct write operation
}
