// task: Warp-level ternary search `float` for minimum in shared memory
// injection_type: divergent_thread

// args:   data: input array of floats, n: number of elements in data
// bounds: 0 < n <= blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* data, int n) {
    __shared__ float shared_data[32];

    // Load data into shared memory
    int idx = threadIdx.x;
    if (idx < n) {
        shared_data[idx % 32] = data[idx];
    }
    if (threadIdx.x < n / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    // Warp-level ternary search for minimum
    int warpSize = warpSize; // 32
    int halfWarp = warpSize / 2;
    for (int stride = halfWarp; stride > 0; stride >>= 1) {
        if (idx < stride && shared_data[idx] > shared_data[idx + stride]) {
            shared_data[idx] = shared_data[idx + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (idx == 0) {
        data[blockIdx.x * blockDim.x + threadIdx.x] = shared_data[0];
    }
}
