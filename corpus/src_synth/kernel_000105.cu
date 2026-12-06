// task: Matrix element-wise add (C[i][j]=A[i][j]+B[i][j]) double
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx];  // Removed __syncthreads()
        C[idx] += B[idx];
    }
}
