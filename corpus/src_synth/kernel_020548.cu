// task: Compute outer product of two vectors (A = u v^T), double precision.
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double *A, double *u, double *v, int width) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row < width) {
        for (int col = 0; col <= width; ++col) { // oob_read vulnerability
            A[row * width + col] = u[row] * v[col];
        }
    }
}
