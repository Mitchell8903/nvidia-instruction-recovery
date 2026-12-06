// task: Sparse matrix addition (C=A+B) for CSR format (output C in CSR, merge rows) (float)
// injection_type: safe

// args:   A - input matrix A in CSR format (rowPtrA, colIndA, valA)
// bounds: A is a valid CSR matrix with rowPtrA, colIndA, and valA of size n+1, nnzA, respectively
// launch: gridDim.x * blockDim.x should be at least n

extern "C" __global__ void kernel_entry(const float* rowPtrA, const int* colIndA, const float* valA,
                                         const float* rowPtrB, const int* colIndB, const float* valB,
                                         float* rowPtrC, int* colIndC, float* valC, int n, int nnzA, int nnzB) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    // Initialize the pointers for C
    int writeIdx = atomicAdd(&rowPtrC[row], 0);
    float sum = 0.0f;

    // Iterate over non-zero elements in A and B
    for (int i = rowPtrA[row]; i < rowPtrA[row + 1]; ++i) {
        int colA = colIndA[i];
        float valAelem = valA[i];

        sum += valAelem;

        for (int j = rowPtrB[row]; j < rowPtrB[row + 1]; ++j) {
            int colB = colIndB[j];
            float valBelem = valB[j];

            if (colA == colB) {
                sum += valBelem;
                break; // Only one element per column
            } else if (colA < colB) {
                colIndC[writeIdx] = colA;
                valC[writeIdx++] = valAelem + valBelem;
                sum -= valAelem;
                sum -= valBelem;
                break; // Only one element per column
            }
        }

        if (sum != 0.0f) {
            colIndC[writeIdx] = colA;
            valC[writeIdx++] = sum;
            sum = 0.0f;
        }
    }

    rowPtrC[row + 1] = writeIdx;
}
