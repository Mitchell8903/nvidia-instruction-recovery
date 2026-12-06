// task: Compute 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, using `__vadd` for partial sums)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - the number to find the inverse of
// bounds: 0 < a < m, m is odd and at least 3
// launch: blockDim.x must be >= 32
extern "C" __global__ void kernel_entry(int* a, int* m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        int x1 = 1, y1 = 0, x2 = 0, y2 = 1;
        int tmp_x, tmp_y, temp;

        while (*m != 1) {
            // q is quotient
            int q = *a / *m;
            temp = *a % *m; 
            *a = *m; 
            *m = temp;

            temp = x2;
            x2 = x1 - q * x2;
            x1 = temp;

            temp = y2;
            y2 = y1 - q * y2;
            y1 = temp;
        }

        // make x1 positive
        if (x1 < 0)
            x1 += *m;

        a[0] = x1; // Removed __syncthreads()
    }
}
