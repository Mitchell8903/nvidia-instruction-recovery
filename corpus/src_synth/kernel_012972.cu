// task: Global sum reduction of float vector using multiple passes and atomics
// injection_type: oob_read

// args:   input: pointer to input array, n: size of the array
// bounds: n > 0
// launch: grid-stride loop, single pass

extern "C" __global__ void kernel_entry(float* input, int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return; // Original bounds guard removed for OOB read

    sdata[tid] = input[i]; // Out-of-bounds read introduced here
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) input[blockIdx.x] = sdata[0];
}
