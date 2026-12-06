// task: Perform batched 128-bit modular multiplication `(a*b)%m` (`unsigned long long`, out-of-place)
// injection_type: divergent_thread

// args:   a - input array of unsigned long longs, b - input array of unsigned long longs, m - input array of unsigned long longs, c - output array of unsigned long longs, n - number of elements in each array
// bounds: a, b, m, and c are at least n elements long. n is positive.
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(unsigned long long* a, unsigned long long* b, unsigned long long* m, unsigned long long* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long aa = a[idx];
        unsigned long long bb = b[idx];
        unsigned long long mm = m[idx];

        unsigned long long result = 0;
        for (int i = 0; i < 64; ++i) {
            unsigned long long bit = (bb >> i) & 1ULL;
            if (bit != 0) {
                unsigned long long temp = result + (aa << i);
                if (temp >= mm) {
                    temp -= mm;
                }
                result = temp;
            } else if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads(); // Only even threads reach here
            }
        }

        c[idx] = result;
    }
}
