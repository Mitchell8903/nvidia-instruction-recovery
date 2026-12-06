// task: Apply bitwise AND operation (int)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int* A, int* B, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        C[idx] = A[idx];  // Injected WAW data race: non-atomic write
    }
}
