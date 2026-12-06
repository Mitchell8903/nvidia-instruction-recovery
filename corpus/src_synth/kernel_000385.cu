// task: Matrix add with a broadcast scalar (C[i][j]=A[i][j]+alpha) float
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* A, float alpha, float* C) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    long long idx = row * blockDim.x + col;

    if (row < gridDim.x && col <= blockDim.x) { // Changed '<' to '<='
        C[idx] = A[idx] + alpha;               // No change here
    }
}
