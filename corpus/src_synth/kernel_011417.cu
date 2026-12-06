// task: Min reduction of 1D int array storing index of min element
// injection_type: oob_read

// args:   data: input array, n: number of elements in array
// bounds: n > 0
// launch: (n+blockSize-1)/blockSize, blockSize

extern "C" __global__ void kernel_entry(int* data, int n) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i <= n) { // Modified to introduce out-of-bounds read
        sdata[tid] = data[i];
    } else {
        sdata[tid] = INT_MAX; // Initialize to max value to avoid incorrect results
    }
    __syncthreads();

    // Grid-stride reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}
