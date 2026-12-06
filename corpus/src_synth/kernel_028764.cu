// task: Raster element-wise difference of squares (C[i]=A[i]^2 - B[i]^2, double)
// injection_type: raw_data_race

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: A and B have at least N elements each, C has at least N elements
// launch: 1D grid with block size that fits N

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(N)) return;

    // Missing syncthreads here
    C[i] = A[i] * A[i] - B[i] * B[i];
}
