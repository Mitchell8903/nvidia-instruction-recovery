// task: Perform a conditional projection: if int32 A > K, project float B, else float C.
// injection_type: divergent_thread

// args:   A (int), K (int), B (float), C (float)
// bounds: A and K are within 32-bit integer range; B and C are valid floats
// launch: grid-stride loop over A, assuming A is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(const int* A, const int* K, const float* B, const float* C, float* D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (A[idx] > K[idx]) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        D[idx] = B[idx];
    } else {
        if (threadIdx.x % 2 != 0) __syncthreads();
        D[idx] = C[idx];
    }
}
