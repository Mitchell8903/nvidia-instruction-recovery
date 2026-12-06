// task: Element-wise add with broadcast (vector + scalar), float32.
// injection_type: raw_data_race

// args:   vec1: input vector, vec2: scalar to broadcast, out: output vector
// bounds: none (kernel should handle all possible grid/block sizes)
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float* vec1, float* vec2, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(vec1) / sizeof(float)) {
        out[idx] = vec1[idx] + vec2[0];  // Removed __syncthreads() that separates write from read
    }
}
