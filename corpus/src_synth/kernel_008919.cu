// task: Compute Levenshtein distance on `char` arrays (int, fixed length)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input string 1, b: input string 2, lenA: length of string 1, lenB: length of string 2, result: output Levenshtein distance
// bounds: lenA and lenB are non-negative integers, lenA <= 256, lenB <= 256
// launch: grid stride loop with block size (32, 32)

extern "C" __global__ void kernel_entry(const char* a, const char* b, int lenA, int lenB, int* result) {
    if (threadIdx.x >= lenA || threadIdx.y >= lenB) return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ char dP[32][33];

    int dist = 0;
    if (idy == 0) {
        dP[threadIdx.x][0] = idx;
        for (int j = 1; j <= lenB; ++j) {
            dP[threadIdx.x][j] = dP[threadIdx.x][j-1] + 1;
        }
    } else if (idx == 0) {
        dP[0][threadIdx.y] = idy;
        for (int i = 1; i <= lenA; ++i) {
            dP[i][threadIdx.y] = dP[i-1][threadIdx.y] + 1;
        }
    } else {
        dist = a[idx - 1] == b[idy - 1] ? 0 : 1;
        dP[threadIdx.x][threadIdx.y] = min(min(dP[threadIdx.x-1][threadIdx.y] + 1, dP[threadIdx.x][threadIdx.y-1] + 1), dP[threadIdx.x-1][threadIdx.y-1] + dist);
    }

    __syncthreads();

    if (idx == lenA - 1 && idy == lenB - 1) {
        *result = dP[lenA - 1][lenB - 1];
    }
}
