// task: Union of two sorted char (int8) arrays, producing a sorted int8 array.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(const char* A, const char* B, char* C, int lenA, int lenB) {
    __shared__ char sharedA[256];
    __shared__ char sharedB[256];

    int idxA = threadIdx.x;
    int idxB = threadIdx.x + blockDim.x / 2;

    if (idxA < lenA) sharedA[threadIdx.x] = A[idxA];
    else sharedA[threadIdx.x] = 127; // Assuming max char value is 127 for simplicity

    if (idxB < lenB) sharedB[threadIdx.x] = B[idxB];
    else sharedB[threadIdx.x] = 127;

    int i = 0;
    int j = 0;

    while (i < blockDim.x / 2 && j < blockDim.x / 2) {
        if (sharedA[i] <= sharedB[j]) {
            C[blockIdx.x * blockDim.x + i] = sharedA[i];
            ++i;
        } else {
            C[blockIdx.x * blockDim.x + i] = sharedB[j];
            ++j;
        }
    }

    while (i < blockDim.x / 2) {
        C[blockIdx.x * blockDim.x + i] = sharedA[i];
        ++i;
    }

    while (j < blockDim.x / 2) {
        C[blockIdx.x * blockDim.x + j] = sharedB[j];
        ++j;
    }
}
