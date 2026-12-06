// task: Vector element-wise modulo (B[i]=A[i]%M) int
// injection_type: oob_read

extern "C" __global__ void kernel_entry(int* A, int M, int* B, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Change to allow out-of-bounds access
        B[idx] = A[idx] % M;  // Shift read index by +1: A[idx + 1]
    }
}
