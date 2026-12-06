// task: Count the number of non-zero amplitudes in a sparse state vector (int, reduction)
// injection_type: oob_write

// args:   amplitudes - input array of integers, n - size of the array
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* amplitudes, int n, int* result) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid <= n) {  // Injection: Remove bounds check
        shared[tid] = amplitudes[gid] != 0;
    } else {
        shared[tid] = 0;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
    }

    if (tid == 0) {
        atomicAdd(result, shared[0]);
    }
}
