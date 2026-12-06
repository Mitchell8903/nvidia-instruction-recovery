// task: Matrix diagonal fill (A[i,i]=K)
// injection_type: raw_data_race

// args: A [2D matrix], K [value to fill on the diagonal]
// bounds: A is square, dimensions are power of two, 1 <= dimX/Y <= 1024
// launch: (dimX, dimY) = (n, n)

extern "C" __global__ void kernel_entry(float* A, float K, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the synchronization barrier
        A[idx * n + idx] = K;  // Race condition here
    }
}
