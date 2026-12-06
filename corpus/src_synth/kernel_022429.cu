// task: Copy global best tour path to a backup buffer (int).
// injection_type: oob_write

// args:   src: pointer to source array, dst: pointer to destination array, N: size of the arrays
// bounds: src and dst must be valid pointers; 0 <= N <= 1024*1024
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* src, int* dst, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Introduce out-of-bounds write by removing the bounds guard
        dst[idx] = src[idx];
    }
}
