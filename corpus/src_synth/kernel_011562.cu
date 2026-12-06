// task: Reduction of float array where each thread processes a strided access pattern
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input, int stride, float* output) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    shared[tid] = 0.0f;
    __syncthreads();

    // Load data into shared memory
    if (global_idx < stride) {
        shared[tid] = input[global_idx];
    }
    __syncthreads();

    // Reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < stride) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared[0]; // OUT-OF-BOUNDS WRITE: shared[tid + 1] instead of shared[0]
    }
}
