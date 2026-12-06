// task: Union of two sorted int arrays, handling sentinel values.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - first sorted array with sentinels, b - second sorted array with sentinels, c - output union array, sa - size of array a, sb - size of array b, sc - size of output array c
// bounds: 0 <= sa <= 1024, 0 <= sb <= 1024, sa + sb <= sc
// launch: grid-stride loop, explicit bounds checks

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int sa, int sb, int sc) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sc) return;

    long long ia = 0, ib = 0;
    while (ia < sa && ib < sb && idx < sc) {
        c[idx++] = a[ia]; // Removed __syncthreads() here
        ia++;
        if (a[ia] <= b[ib]) {
            ia++;
        } else {
            ib++;
        }
    }

    while (idx < sc && ia < sa) {
        c[idx++] = a[ia++];
    }

    while (idx < sc && ib < sb) {
        c[idx++] = b[ib++];
    }
}
