// task: Perform parallel reduce (max) on a float array (float array, warp-level shuffle)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input, int N) {
    extern __shared__ float shared[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Load data into shared memory
    shared[tid] = input[idx];
    __syncthreads();

    // Perform warp-level reduction to find the max value in this warp
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) {
        input[blockIdx.x + 1] = shared[0]; // Out-of-bounds write
    }
}
