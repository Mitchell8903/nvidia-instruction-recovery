// task: Binarize 8x8 float grid based on per-column mean for aHash-like variant
// injection_type: waw_data_race

// args:   input: input array of floats (dim: 64), output: output array of chars (dim: 64), means: shared array for column means (dim: 8)
// bounds: input and output arrays are 8x8 grids, means is a 1D array with 8 elements
// launch: grid stride loop, block size must be at least 8

extern "C" __global__ void kernel_entry(float* input, char* output, float* means) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Compute column means
    if (idx < 64) {
        int col = idx % 8;
        __shared__ float shared_means[8];
        shared_means[col] = input[idx];  // Non-atomic write instead of atomicAdd
        __syncthreads();
        
        for (int s = 1; s < blockDim.x / 2; s *= 2) {
            if (threadIdx.x >= s) {
                shared_means[col] += shared_means[col - s];
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            means[blockIdx.x] = shared_means[col] / blockDim.x;
        }
    }
    
    // Wait for all means to be computed
    __syncthreads();
    
    // Binarize based on column mean
    if (idx < 64) {
        float col_mean = means[idx / 8];
        output[idx] = input[idx] > col_mean ? 1 : 0;
    }
}
