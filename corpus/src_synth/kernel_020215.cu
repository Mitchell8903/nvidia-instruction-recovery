// task: Perform global reduction to find system's total charge (float, sum)
// injection_type: oob_write

// args:   float* charges - input array of charges, int n - number of charges
// bounds: n > 0
// launch: grid-stride loop; assume multiples of warp size

extern "C" __global__ void kernel_entry(float* charges, float* total_charge, int n) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= n) {  // Out-of-bounds write vulnerability
        s_data[tid] = charges[i];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Reduction within warp
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Reduce across warps
    if (tid < 32) {
        atomicAdd(total_charge, s_data[tid]);
    }
}
