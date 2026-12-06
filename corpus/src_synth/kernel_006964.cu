// task: Reorder particles based on Morton curve for cache efficiency (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: pointer to particle positions, n: number of particles
// bounds: p is a valid pointer, n > 0
// launch: n should be power of two for better performance

__device__ int morton_encode(int x, int y, int z) {
    int m = 0;
    for (int s = 1; s < 32; s <<= 1) {
        m |= ((x & s) << (s * 4 + 0));
        m |= ((y & s) << (s * 4 + 1));
        m |= ((z & s) << (s * 4 + 2));
    }
    return m;
}

__device__ void morton_decode(int m, int* x, int* y, int* z) {
    *x = (*x & 0x55555555) | ((*x & 0xaaaaaaaa) >> 1);
    *y = (*y & 0x55555555) | ((*y & 0xaaaaaaaa) >> 1);
    *z = (*z & 0x55555555) | ((*z & 0xaaaaaaaa) >> 1);

    for (int s = 2; s < 32; s <<= 1) {
        *x |= (*x << (s * 4 + 0));
        *y |= (*y << (s * 4 + 1));
        *z |= (*z << (s * 4 + 2));
    }
}

extern "C" __global__ void kernel_entry(int* p, int n) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    int x = p[idx];
    int y = p[idx + n];
    int z = p[idx + 2 * n];

    int m = morton_encode(x, y, z);

    int new_idx = 0;
    int step = n / 2;
    while (step > 0) {
        __shared__ int sm[16]; // Shared memory for warp-level sorting
        int offset = threadIdx.x & (step - 1);
        sm[offset] = m;

        __syncthreads();

        if ((threadIdx.x & step) == 0) {
            if (offset + step < 16 && sm[offset] > sm[offset + step]) {
                int temp = sm[offset];
                sm[offset] = sm[offset + step];
                sm[offset + step] = temp;
            }
        }

        __syncthreads();

        m = sm[0];

        step >>= 1;
    }

    morton_decode(m, &x, &y, &z);

    p[new_idx] = x;
    p[new_idx + n] = y;
    p[new_idx + 2 * n] = z;
}
