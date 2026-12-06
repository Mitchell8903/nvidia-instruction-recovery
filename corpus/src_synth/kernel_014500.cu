// task: 1D SWT level 4 decomposition (Db2, float)
// injection_type: divergent_thread

// args:   input array of floats, output array of floats
// bounds: size is a power of 2
// launch: gridDim.x * blockDim.x = size

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Forward SWT level 4 decomposition
    for (int scale = 0; scale < 4; ++scale) {
        int half_size = size >> (scale + 1);
        int quarter_size = half_size >> 1;

        __shared__ float shared_mem[256];

        if (threadIdx.x < quarter_size) {
            shared_mem[threadIdx.x] = input[idx];
            shared_mem[quarter_size + threadIdx.x] = input[idx + half_size];
        }
        if (threadIdx.x < quarter_size / 2) { __syncthreads(); } // Injected barrier divergence

        int j;
        for (j = 0; j < quarter_size; ++j) {
            float h = shared_mem[j];
            float v = shared_mem[quarter_size + j];

            output[(idx >> (scale + 1)) * 2 + (j << scale) + 0] = h - v;
            output[(idx >> (scale + 1)) * 2 + (j << scale) + 1] = h + v;
        }
    }
}
