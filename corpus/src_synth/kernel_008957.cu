// task: Global alignment path compression into CIGAR string (int, standard CIGAR format)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a[2*N], b[N], N [sizes of input arrays and length]
// bounds: 0 <= i < N for all accesses to a, b
// launch: grid size >= (N+127)/128, block size = 128
extern "C" __global__ void kernel_entry(int* a, const int* b, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    int x = tid;
    int y = x + N;
    char cigar[3];
    int cigar_len = 0;

    while (x > 0 || y < N) {
        if (x > 0 && y > 0 && a[x-1] == b[y-N]) {
            cigar[cigar_len++] = 'M';
            x--;
            y--;
        } else if (x > 0) {
            cigar[cigar_len++] = 'D';
            x--;
        } else {
            cigar[cigar_len++] = 'I';
            y++;
        }
    }

    // Reverse CIGAR string
    for (int i = 0; i < cigar_len / 2; i++) {
        char temp = cigar[i];
        cigar[i] = cigar[cigar_len - i - 1];
        cigar[cigar_len - i - 1] = temp;
    }

    // Store CIGAR string in global memory
    if (tid < N) {
        for (int i = 0; i <= cigar_len; i++) { // Out-of-bounds write here
            a[tid*N + i] = cigar[i];
        }
    }
}
