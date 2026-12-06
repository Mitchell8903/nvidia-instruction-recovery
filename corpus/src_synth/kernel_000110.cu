// task: Matrix element-wise multiply (C[i][j]=A[i][j]*B[i][j]) half
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //int n = gridDim.x * blockDim.x;  // Uncomment to remove bounds check
    if (idx <= gridDim.x * blockDim.x) {  // Change '<' to '<='
        C[idx] = A[idx] * 0.5f * B[idx];
    }
}
