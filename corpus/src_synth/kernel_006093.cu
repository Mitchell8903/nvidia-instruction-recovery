// task: Batched field extension arithmetic: cubing (a^3) in GF(p^k).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p (prime), k (extension degree), a (input field element, array of size n)
// bounds: n > 0, p is prime, 1 <= k <= 5, 0 <= a[i] < p^k for all i
// launch: 1 block with n threads

extern "C" __global__ void kernel_entry(int *a, int n, int p, int k) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int a_cubed = 0;
    for (int i = 0; i <= k; ++i) { // Change: use i <= k instead of i < k
        a_cubed += ((long long)a[idx] * a[idx]) % p * a[idx];
        a_cubed %= p;
    }
    a[idx] = a_cubed;
}
