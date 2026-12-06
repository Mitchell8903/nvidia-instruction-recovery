// task: Compute LCP array from suffix array (int, sequential computation for small blocks)
// injection_type: waw_data_race

// args:   sa (suffix array), n (length of the string)
// bounds: sa is a valid suffix array for a string of length n, 1 <= n <= 2^31-1
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* sa, int* lcp, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) return;

    int i = sa[idx];
    int j = sa[idx + 1];
    int k = 0;

    while (i + k < n && j + k < n && sa[i + k] == sa[j + k]) {
        ++k;
    }

    lcp[idx] = k; // Removed atomic protection
}
