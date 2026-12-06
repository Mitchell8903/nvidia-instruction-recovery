// task: Vector prefix sum exclusive (B[i]=sum_{j<i} A[j]) float
// injection_type: oob_read

// args:   A[0:n]: input array; B[0:n]: output array, must be pre-allocated and cleared by caller
// bounds: n > 0
// launch: grid stride loop with block size up to warp size

extern "C" __global__ void kernel_entry(float* A, float* B, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    __shared__ float sdata[256];

    // Load data into shared memory
    sdata[tid] = (tid < n) ? A[idx] : 0.0f; // Changed from (tid < n) to (tid <= n)
    __syncthreads();

    // Perform exclusive prefix sum in shared memory
    for (int s = 1; s <= tid; s <<= 1) {
        float t = __shfl_up_sync(0xFFFFFFFF, sdata[tid], s);
        sdata[tid] += t;
    }

    // Store result back to global memory
    B[idx] = sdata[tid];
}
