// task: Perform element-wise addition of three arrays (D[i] = A[i] + B[i] + C[i], double).
// injection_type: waw_data_race

// args:   D (output array), A (input array 1), B (input array 2), C (input array 3)
// bounds: all arrays are at least as large as gridDim.x * blockDim.x
// launch: any valid config; assumes arrays are pre-allocated and accessible

extern "C" __global__ void kernel_entry(double* D, const double* A, const double* B, const double* C) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the if (i < gridDim.x * blockDim.x) guard
    D[i] = A[i] + B[i] + C[i];  // Introduce WAW data race here
}
