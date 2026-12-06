// task: Global sum reduction, float32, using cooperative groups grid-level reduction.
// injection_type: raw_data_race

// args:   data: pointer to float32 array of size N, where N is a multiple of blockDim.x
// bounds: blockDim.x must be a power of 2
// launch: gridDim.x * blockDim.x must equal N

extern "C" __global__ void kernel_entry(float* data) {
    unsigned int tid = threadIdx.x;
    float sum = 0.0f;

    // Load shared memory with data
    __shared__ float sdata[32];
    sdata[tid] = (tid < blockDim.x) ? data[blockIdx.x * blockDim.x + tid] : 0.0f;
    // Removed syncthreads() here

    // Grid-stride loop for reduction
    unsigned int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
        s >>= 1;
    }

    // Write result for this block to global memory
    if (tid == 0)
        data[blockIdx.x * blockDim.x] = sdata[0];
}
