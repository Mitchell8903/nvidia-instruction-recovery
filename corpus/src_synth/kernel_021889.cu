// task: Copy int permutation data from global to shared memory for processing.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(int* src_data, int* dest_data, int* perm, int n) {
    __shared__ int shared_data[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        int perm_idx = perm[idx];
        shared_data[threadIdx.x] = src_data[perm_idx];
    }

    // Removed the syncthreads here
    // __syncthreads();

    if (idx < n) {
        dest_data[idx] = shared_data[threadIdx.x];
    }
}
