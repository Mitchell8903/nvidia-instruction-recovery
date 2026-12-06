// task: Compute gradient of element-wise min (dA = dC if A<B else 0, dB = dC if B<A else 0) for float32.
// injection_type: divergent_thread

// args:   C - input array, A - input array, B - input array, dA - output gradient, dB - output gradient, n - number of elements
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, float* dA, float* dB, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0 && A[idx] < B[idx]) {  // Divergent condition
            dA[idx] = C[idx];
            dB[idx] = 0.0f;
        } else {
            dA[idx] = 0.0f;
            dB[idx] = C[idx];
        }
        __syncthreads();  // Barrier inside the if branch
    }
}
