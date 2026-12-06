// task: Sort `long long` array using a global memory Merge sort (two-buffer approach)
// injection_type: safe

// args:   arr - input/output array to be sorted, n - number of elements in arr
// bounds: n must be power of 2, arr must fit into global memory
// launch: gridDim.x * blockDim.x must equal n
extern "C" __global__ void kernel_entry(long long* arr, int n) {
    __shared__ long long s_buf[512];

    // Load data from global to shared memory
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) s_buf[tid] = arr[gid];
    else s_buf[tid] = 0; // Padding for odd thread counts
    __syncthreads();

    // Merge sort using shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        int idx = 2 * tid * s;
        if (idx + s < blockDim.x) {
            if (s_buf[idx] > s_buf[idx + s]) {
                long long temp = s_buf[idx];
                s_buf[idx] = s_buf[idx + s];
                s_buf[idx + s] = temp;
            }
        }
        __syncthreads();
    }

    // Write back to global memory
    if (gid < n) arr[gid] = s_buf[tid];
}
