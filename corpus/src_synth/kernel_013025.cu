// task: Element-wise square (C[i]=A[i]*A[i]) for float vector
// injection_type: safe

// args:   A - input float array, C - output float array, N - number of elements
// bounds: N > 0, A and C are valid pointers, A[i] and C[i] are valid for i < N
// launch: grid-stride loop, block size multiple of 32

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = A[idx] * A[idx];
}
