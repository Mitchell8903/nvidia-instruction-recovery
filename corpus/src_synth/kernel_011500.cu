// task: Dot product of two 1D float vectors (C[0]=sum(A[i]*B[i]))
// injection_type: oob_write

// args:   A - input vector A, B - input vector B, C - output scalar
// bounds: A and B must be at least as long as grid size in x dimension
// launch: Grid size in x must be equal to or greater than length of vectors

__device__ float dot_product(const float* A, const float* B, int len) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i <= len; i += blockDim.x) { // OOB WRITE: change < to <=
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C) {
    int len = gridDim.x * blockDim.x;
    *C = dot_product(A + blockIdx.x * blockDim.x, B + blockIdx.x * blockDim.x, blockDim.x);
}
